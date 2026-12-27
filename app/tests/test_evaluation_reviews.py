"""Phase 6 — human evaluation-review + blind A/B session tests.

Exercises evaluation_reviews.py directly (pure module, no server) across the
plan's success criteria: blind labels hide identity, stale evidence is rejected,
history is bounded/append-only, and feedback structurally cannot promote.
"""

import ast
import datetime
import errno
import inspect
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import evaluation_reviews as er
from tests import hypothesis_profile as _hypothesis_profile
import pursena_lora_review
from tests.refactor_patch_helpers import patch_family

assert _hypothesis_profile.ACTIVE_SETTINGS is not None

PROD = {"evidence": {"evaluation_spec_sha256": "ps", "checkpoint_sha256": "pc", "adapter_generation_sha256": "pg"}}
CAND = {"evidence": {"evaluation_spec_sha256": "cs", "checkpoint_sha256": "cc", "adapter_generation_sha256": "cg"}}
PAIRS = [{"id": "p1", "text": "hello", "seed": 1}]
AUDIO = {"production": {"p1": "/models/voice/p1.wav"},
         "candidate": {"p1": "/models/voice/candidates/c1/p1.wav"}}


def _fp():
    return er.evidence_fingerprint(PROD, CAND)


def _mk(d, **kwargs):
    return er.create_session(d, "voice_x", "cand1", _fp(), PAIRS, AUDIO, **kwargs)


def _session_labels(reviews_dir, session_id):
    with open(er._session_path(reviews_dir, session_id), encoding="utf-8") as fh:
        return json.load(fh)["labels"]


class BlindSessionTests(unittest.TestCase):
    def test_session_payload_hides_identity(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            blob = json.dumps(sess)
            # No role words, labels, fingerprint, or audio paths reach the client.
            self.assertNotIn("production", blob)
            self.assertNotIn("candidate", blob)
            self.assertNotIn("labels", blob)
            self.assertNotIn("fingerprint", blob)
            self.assertNotIn(".wav", blob)
            self.assertEqual({"id", "text"}, set(sess["pairs"][0].keys()))
            # The audio paths are stored server-side, reachable only via the getter.
            path_a = er.get_session_audio_path(d, sess["session_id"], "A", "p1")
            path_b = er.get_session_audio_path(d, sess["session_id"], "B", "p1")
            self.assertNotEqual(path_a, path_b)
            self.assertEqual({path_a, path_b},
                             {"/models/voice/p1.wav", "/models/voice/candidates/c1/p1.wav"})

    def test_blind_assignment_varies_across_sessions(self):
        with tempfile.TemporaryDirectory() as d:
            roles_for_a = set()
            for _ in range(50):
                sess = _mk(d)
                roles_for_a.add(_session_labels(d, sess["session_id"])["A"])
            self.assertEqual({"production", "candidate"}, roles_for_a)

    def test_non_blind_session_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d, blind=False)
            self.assertEqual("production", _session_labels(d, sess["session_id"])["A"])


class SubmitTests(unittest.TestCase):
    def test_choice_resolves_to_the_hidden_role(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d, automated_recommended="cand1")
            labels = _session_labels(d, sess["session_id"])
            res = er.submit(d, "voice_x", sess["session_id"], "A", _fp(),
                            rating=5, notes="clear winner")
            self.assertEqual(labels["A"], res["revealed"]["choice_role"])
            self.assertEqual("cand1", res["automated"]["recommended_candidate"])
            self.assertEqual(5, res["human"]["rating"])
            # Session consumed.
            self.assertFalse(os.path.exists(er._session_path(d, sess["session_id"])))

    def test_tie_is_supported(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            res = er.submit(d, "voice_x", sess["session_id"], "tie", _fp())
            self.assertEqual("tie", res["human"]["choice_role"])

    def test_stale_evidence_is_rejected_and_writes_no_record(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            changed = dict(_fp(), production_checkpoint_sha256="DIFFERENT")
            with self.assertRaises(er.ReviewError):
                er.submit(d, "voice_x", sess["session_id"], "A", changed)
            self.assertEqual([], er.list_reviews(d, "voice_x"))

    def test_unknown_session_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(er.ReviewError):
                er.submit(d, "voice_x", "review_deadbeef", "A", _fp())

    def test_wrong_adapter_for_session_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            with self.assertRaises(er.ReviewError):
                er.submit(d, "voice_y", sess["session_id"], "A", _fp())

    def test_invalid_choice_and_rating_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            with self.assertRaises(er.ReviewError):
                er.submit(d, "voice_x", sess["session_id"], "C", _fp())
            sess2 = _mk(d)
            with self.assertRaises(er.ReviewError):
                er.submit(d, "voice_x", sess2["session_id"], "A", _fp(), rating=9)

    def test_concurrent_double_submit_records_exactly_once(self):
        # A double-click (two submits for one session) must produce ONE record,
        # not two. The pending session is the atomic single-use claim.
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            successes, errors = [], []
            barrier = threading.Barrier(8)

            def worker():
                barrier.wait()  # release all threads together to maximize overlap
                try:
                    er.submit(d, "voice_x", sess["session_id"], "A", _fp())
                    successes.append(1)
                except er.ReviewError:
                    errors.append(1)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(1, sum(successes))
            self.assertEqual(7, sum(errors))
            self.assertEqual(1, len(er.list_reviews(d, "voice_x")))
            # Session consumed exactly once.
            self.assertFalse(os.path.exists(er._session_path(d, sess["session_id"])))

    def test_notes_are_clamped_and_unicode_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            sess = _mk(d)
            note = "café 日本語 " + "z" * 5000
            res = er.submit(d, "voice_x", sess["session_id"], "A", _fp(), notes=note)
            self.assertLessEqual(len(res["human"]["notes"]), er.MAX_NOTE_CHARS)
            self.assertTrue(res["human"]["notes"].startswith("café 日本語"))


class HistoryTests(unittest.TestCase):
    def _submit_one(self, d, notes):
        sess = _mk(d)
        return er.submit(d, "voice_x", sess["session_id"], "A", _fp(), notes=notes)

    def test_history_is_bounded_keeping_newest(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(er.MAX_REVIEWS + 10):
                self._submit_one(d, f"note-{i}")
            reviews = er.list_reviews(d, "voice_x")
            self.assertEqual(er.MAX_REVIEWS, len(reviews))
            # newest first, and the oldest 10 were dropped
            self.assertEqual(f"note-{er.MAX_REVIEWS + 9}", reviews[0]["human"]["notes"])
            kept_notes = {r["human"]["notes"] for r in reviews}
            self.assertNotIn("note-0", kept_notes)

    def test_existing_records_are_not_mutated_by_new_submissions(self):
        with tempfile.TemporaryDirectory() as d:
            first = self._submit_one(d, "first")
            self._submit_one(d, "second")
            reviews = er.list_reviews(d, "voice_x")
            match = [r for r in reviews if r["human"]["notes"] == "first"]
            self.assertEqual(1, len(match))
            self.assertEqual(first["review_id"], match[0]["id"])

    def test_cleanup_reports_count_and_freed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            self._submit_one(d, "a")
            self._submit_one(d, "b")
            result = er.cleanup(d, "voice_x")
            self.assertEqual(2, result["removed_count"])
            self.assertGreater(result["freed_bytes"], 0)
            self.assertEqual([], er.list_reviews(d, "voice_x"))

    def test_failed_cleanup_is_explicit_and_preserves_history_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            self._submit_one(directory, "retained")
            path = er._store_path(directory, "voice_x")
            with open(path, "rb") as stream:
                before = stream.read()
            original = er.os.unlink
            def refuse(target, *args, **kwargs):
                if os.path.abspath(target) == os.path.abspath(path):
                    raise PermissionError("synthetic locked history")
                return original(target, *args, **kwargs)
            with patch.object(er.os, "unlink", side_effect=refuse):
                with self.assertRaisesRegex(er.ReviewError, "remove review history"):
                    er.cleanup(directory, "voice_x")
            with open(path, "rb") as stream:
                self.assertEqual(before, stream.read())
            self.assertEqual("retained", er.list_reviews(directory, "voice_x")[0]["human"]["notes"])
            result = er.cleanup(directory, "voice_x")
            self.assertEqual(1, result["removed_count"])
            self.assertGreater(result["freed_bytes"], 0)
            self.assertFalse(os.path.exists(path))
            self.assertEqual({"removed_count": 0, "freed_bytes": 0}, er.cleanup(directory, "voice_x"))

    def test_list_on_missing_store_is_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual([], er.list_reviews(d, "never_reviewed"))

    def test_summarize_tallies_preferences(self):
        with tempfile.TemporaryDirectory() as d:
            # Force known roles by using non-blind sessions (A == production).
            for choice, _role in (("A", "production"), ("B", "candidate"),
                                   ("B", "candidate"), ("tie", "tie")):
                sess = _mk(d, blind=False)
                er.submit(d, "voice_x", sess["session_id"], choice, _fp())
            summary = er.summarize(d, "voice_x")
            self.assertEqual(4, summary["count"])
            self.assertEqual(1, summary["preferred_production"])
            self.assertEqual(2, summary["preferred_candidate"])
            self.assertEqual(1, summary["tie"])
            self.assertIsNotNone(summary["latest_at"])

    def test_summarize_empty_is_zeroed(self):
        with tempfile.TemporaryDirectory() as d:
            summary = er.summarize(d, "never_reviewed")
            self.assertEqual(0, summary["count"])
            self.assertIsNone(summary["latest_at"])


class SafetyTests(unittest.TestCase):
    def test_module_cannot_promote_or_touch_manifest(self):
        # Structural guarantee (not a substring check — the docstring mentions
        # "promote"): the module imports no promotion code and calls nothing
        # named like promote. Human feedback therefore cannot promote a checkpoint.
        tree = ast.parse(inspect.getsource(er))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        self.assertNotIn("core", imported)
        self.assertFalse(any("lora" in module for module in imported))
        self.assertFalse(any("promot" in module.lower() for module in imported))
        called = [node.func.id for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        self.assertFalse(any("promot" in name.lower() for name in called))

    def test_prune_removes_only_aged_sessions(self):
        with tempfile.TemporaryDirectory() as d:
            fresh = _mk(d)
            # A session pruned with a zero-age budget should be removed.
            er.prune_sessions(d, max_age_seconds=0)
            self.assertFalse(os.path.exists(er._session_path(d, fresh["session_id"])))




class SessionTimezonePruningTests(unittest.TestCase):
    def test_timezone_free_records_are_invalid_without_blocking_aware_sessions(self):
        import datetime
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(er._sessions_dir(tmp))
            directory.mkdir()
            now = datetime.datetime.now(datetime.timezone.utc)
            timestamps = {
                "naive-old.json": "2025-01-01T00:00:00",
                "naive-recent.json": now.replace(tzinfo=None).isoformat(),
                "aware-old.json": (now - datetime.timedelta(hours=8)).isoformat(),
                "aware-offset-old.json": (now - datetime.timedelta(hours=8)).astimezone(
                    datetime.timezone(datetime.timedelta(hours=5))).isoformat(),
                "aware-recent.json": now.isoformat(),
                "invalid.json": "not-a-timestamp",
                "null.json": None,
            }
            for name, timestamp in timestamps.items():
                (directory / name).write_text(json.dumps({"created_at": timestamp}))
            recent = (directory / "aware-recent.json").read_bytes()
            self.assertEqual(set(timestamps) - {"aware-recent.json"}, set(er.prune_sessions(tmp)))
            self.assertEqual(recent, (directory / "aware-recent.json").read_bytes())
            self.assertEqual(sorted(["aware-recent.json"] + [name + ".lock" for name in timestamps]),
                             sorted(p.name for p in directory.iterdir()))
            created = _mk(tmp, blind=False)
            self.assertEqual("/models/voice/p1.wav",
                             er.get_session_audio_path(tmp, created["session_id"], "A", "p1"))
            self.assertEqual(recent, (directory / "aware-recent.json").read_bytes())


class ReviewStoreShapeTests(unittest.TestCase):
    def test_nonobject_store_listing_and_summary_are_empty_without_mutation(self):
        from pathlib import Path
        for payload in ([{'unknown': 'data'}], 'bad', 7, True, [], None):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as directory:
                path = Path(er._store_path(directory, 'voice_x'))
                content = json.dumps(payload).encode()
                path.write_bytes(content)
                self.assertEqual([], er.list_reviews(directory, 'voice_x'))
                self.assertEqual({'count': 0, 'preferred_production': 0,
                                  'preferred_candidate': 0, 'tie': 0, 'latest_at': None},
                                 er.summarize(directory, 'voice_x'))
                self.assertEqual(content, path.read_bytes())

    def test_submission_to_nonobject_store_records_one_evidence_bound_review(self):
        from pathlib import Path
        for payload in ([{'unknown': 'data'}], 'bad', 7, True, [], None):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as directory:
                session = _mk(directory, blind=False)
                path = Path(er._store_path(directory, 'voice_x'))
                path.write_text(json.dumps(payload), encoding='utf-8')
                result = er.submit(directory, 'voice_x', session['session_id'], 'A', _fp(), notes='known vote')
                reviews = er.list_reviews(directory, 'voice_x')
                self.assertEqual(1, len(reviews))
                self.assertEqual(result['review_id'], reviews[0]['id'])
                self.assertEqual(_fp(), reviews[0]['evidence'])
                self.assertEqual('production', reviews[0]['human']['choice_role'])
                self.assertEqual('known vote', reviews[0]['human']['notes'])
                self.assertFalse(Path(er._session_path(directory, session['session_id'])).exists())
                self.assertEqual(1, er.summarize(directory, 'voice_x')['preferred_production'])

    def test_cleanup_already_handles_nonobject_store(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(er._store_path(directory, 'voice_x'))
            content = b'["unusable"]'
            path.write_bytes(content)
            self.assertEqual({'removed_count': 0, 'freed_bytes': len(content)},
                             er.cleanup(directory, 'voice_x'))
            self.assertFalse(path.exists())


class ReviewCleanupSerializationTests(unittest.TestCase):
    def test_cleanup_waits_for_real_submission_then_removes_complete_history(self):
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            first = _mk(tmp)
            er.submit(tmp, "voice_x", first["session_id"], "tie", _fp())
            second = _mk(tmp)
            store = Path(er._store_path(tmp, "voice_x"))
            before = store.read_bytes()
            publishing, release, cleanup_started, cleanup_done = (threading.Event() for _ in range(4))
            results, errors = [], []
            original_write = er.atomic_json_write
            def paused_write(document, path, **kwargs):
                if Path(path) == store:
                    publishing.set()
                    if not release.wait(5):
                        raise RuntimeError("test did not release store publication")
                return original_write(document, path)
            def submit():
                try:
                    er.submit(tmp, "voice_x", second["session_id"], "tie", _fp())
                except Exception as error:
                    errors.append(error)
            def clean():
                cleanup_started.set()
                try:
                    results.append(er.cleanup(tmp, "voice_x"))
                except Exception as error:
                    errors.append(error)
                finally:
                    cleanup_done.set()
            with patch.object(er, "atomic_json_write", side_effect=paused_write):
                writer = threading.Thread(target=submit)
                remover = threading.Thread(target=clean)
                writer.start()
                try:
                    self.assertTrue(publishing.wait(3))
                    remover.start()
                    self.assertTrue(cleanup_started.wait(3))
                    cleanup_finished_before_release = cleanup_done.wait(.25)
                    visible_before_release = store.read_bytes() if store.exists() else None
                finally:
                    release.set()
                    writer.join(3)
                    if remover.ident is not None:
                        remover.join(3)
                self.assertFalse(writer.is_alive())
                self.assertFalse(remover.is_alive())
            self.assertEqual([], errors)
            self.assertFalse(store.exists(), "submission resurrected a supposedly deleted history")
            self.assertEqual(2, results[0]["removed_count"])
            self.assertGreater(results[0]["freed_bytes"], len(before))
            self.assertFalse(cleanup_finished_before_release)
            self.assertEqual(before, visible_before_release)
            self.assertFalse(Path(er._session_path(tmp, second["session_id"])).exists())

    def test_cleanup_of_absent_directory_has_no_filesystem_side_effect(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            absent = Path(tmp) / "not-created"
            self.assertEqual({"removed_count": 0, "freed_bytes": 0}, er.cleanup(str(absent), "voice_x"))
            self.assertFalse(absent.exists())


class ReviewConsumptionFailureTests(unittest.TestCase):
    def test_actual_http_consumption_errors_leave_session_and_history_retryable(self):
        from pathlib import Path
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import lora
        for error in (PermissionError("read-only sessions"), OSError(5, "session I/O error")):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as tmp:
                first = _mk(tmp)
                er.submit(tmp, "voice_x", first["session_id"], "tie", _fp())
                pending = _mk(tmp)
                session = Path(er._session_path(tmp, pending["session_id"]))
                store = Path(er._store_path(tmp, "voice_x"))
                session_before, store_before = session.read_bytes(), store.read_bytes()
                original_unlink = er.os.unlink
                def fail_consumption(path, *args, **kwargs):
                    if Path(path) == session:
                        raise error
                    return original_unlink(path, *args, **kwargs)
                app = FastAPI()
                app.include_router(lora.router)
                endpoint = f"/api/lora/models/voice_x/review/session/{pending['session_id']}"
                with patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", tmp), \
                     patch.object(lora, "_current_evidence_fingerprint", return_value=_fp()), \
                     TestClient(app) as client:
                    with patch.object(er.os, "unlink", side_effect=fail_consumption):
                        response = client.post(endpoint, json={"choice": "tie", "rating": 4})
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertIn("consume review session", response.json()["detail"])
                    self.assertEqual(session_before, session.read_bytes())
                    self.assertEqual(store_before, store.read_bytes())
                    retry = client.post(endpoint, json={"choice": "tie", "rating": 4})
                    self.assertEqual(200, retry.status_code, retry.text)
                    self.assertFalse(session.exists())
                    reviews = er.list_reviews(tmp, "voice_x")
                    self.assertEqual(2, len(reviews))
                    self.assertEqual(1, sum(review["human"]["rating"] == 4 for review in reviews))
                    committed = store.read_bytes()
                    duplicate = client.post(endpoint, json={"choice": "tie", "rating": 4})
                    self.assertEqual(409, duplicate.status_code)
                    self.assertEqual(committed, store.read_bytes())


def _valid_journal_document(session_id="review_1", adapter_id="voice_x", version=1):
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    session = {
        "session_id": session_id,
        "adapter_id": adapter_id,
        "candidate_id": "cand1",
        "created_at": now,
        "blind": True,
        "labels": {"A": "production", "B": "candidate"},
        "audio": {"A": {"p1": "/models/voice/p1.wav"}, "B": {"p1": "/models/voice/candidates/c1/p1.wav"}},
        "fingerprint": _fp(),
        "build": {"short_revision": "abc1234"},
        "automated": {"recommended_candidate": "cand1"},
    }
    record = {
        "id": "hr_" + session_id,
        "created_at": now,
        "adapter_id": adapter_id,
        "candidate_id": "cand1",
        "blind": True,
        "evidence": _fp(),
        "build": {"short_revision": "abc1234"},
        "automated": {"recommended_candidate": "cand1"},
        "human": {"choice_role": "tie", "rating": 3, "notes": "ok"},
    }
    return {"version": version, "session": session, "record": record}


_JSON_PRIMITIVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10, 10),
    st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
)
_JSON_VALUES = st.recursive(
    _JSON_PRIMITIVES,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(max_size=8), children, max_size=4),
    ),
    max_leaves=12,
)


class ReviewJsonAndShapeSafetyTests(unittest.TestCase):
    def test_depth_1500_json_is_rejected_without_recursion_error(self):
        deep_obj = '{"a":' * 1500 + '1' + '}' * 1500
        with tempfile.TemporaryDirectory() as directory:
            pending_dir = Path(directory) / "_pending_decisions"
            sessions_dir = Path(er._sessions_dir(directory))
            pending_dir.mkdir(parents=True)
            sessions_dir.mkdir(parents=True)

            deep_journal = pending_dir / "review_deep.json"
            deep_journal.write_text(deep_obj, encoding="utf-8")
            with self.assertRaises(er.ReviewError):
                er._get_decision_journal(str(deep_journal))
            with self.assertRaises(er.ReviewError):
                er.list_reviews(directory, "voice_x")
            deep_journal.unlink()

            # Deep session file during pending-decision recovery must raise ReviewError,
            # never silently treat the session as missing/consumed.
            valid_doc = _valid_journal_document("review_rec", "voice_x")
            rec_journal = pending_dir / "review_rec.json"
            rec_journal.write_text(json.dumps(valid_doc), encoding="utf-8")
            rec_session = sessions_dir / "review_rec.json"
            rec_session.write_text(deep_obj, encoding="utf-8")
            with self.assertRaisesRegex(er.ReviewError, "verify pending review decision session"):
                er.list_reviews(directory, "voice_x")
            self.assertFalse(Path(er._store_path(directory, "voice_x")).exists())
            rec_journal.unlink()

            # Deep session file on playback, submit, and prune.
            with self.assertRaises(er.ReviewError):
                er.get_session_audio_path(directory, "review_rec", "A", "p1")
            with self.assertRaises(er.ReviewError):
                er.submit(directory, "voice_x", "review_rec", "A", _fp())
            with patch("review_startup.record_failure") as diagnostic:
                self.assertEqual([], er.prune_sessions(directory, max_age_seconds=0))
            self.assertTrue(rec_session.exists())
            self.assertTrue(any(call.args and call.args[0] == "review_session_prune_failed"
                                for call in diagnostic.call_args_list))
            rec_session.unlink()

            # Deep store file falls back to empty without crashing or mutating disk.
            store_path = Path(er._store_path(directory, "voice_x"))
            store_path.write_text(deep_obj, encoding="utf-8")
            self.assertEqual([], er.list_reviews(directory, "voice_x"))
            self.assertEqual(deep_obj, store_path.read_text(encoding="utf-8"))

    def test_explicit_recursion_error_from_json_loads_is_converted(self):
        with tempfile.TemporaryDirectory() as directory:
            pending_dir = Path(directory) / "_pending_decisions"
            sessions_dir = Path(er._sessions_dir(directory))
            pending_dir.mkdir(parents=True)
            sessions_dir.mkdir(parents=True)

            journal_path = pending_dir / "review_1.json"
            journal_path.write_text("{}", encoding="utf-8")
            with patch.object(er.json, "loads", side_effect=RecursionError("synthetic depth")):
                with self.assertRaises(er.ReviewError):
                    er._get_decision_journal(str(journal_path))

            doc = _valid_journal_document("review_1", "voice_x")
            journal_path.write_text(json.dumps(doc), encoding="utf-8")
            session_path = sessions_dir / "review_1.json"
            session_path.write_text("{}", encoding="utf-8")
            real_loads = er.json.loads
            calls = []

            def fail_on_session(text, *args, **kwargs):
                calls.append(text)
                if text == "{}":
                    raise RecursionError("synthetic session depth")
                return real_loads(text, *args, **kwargs)

            with patch.object(er.json, "loads", side_effect=fail_on_session):
                with self.assertRaisesRegex(er.ReviewError, "verify pending review decision session"):
                    er.list_reviews(directory, "voice_x")
            self.assertGreaterEqual(len(calls), 2)

            journal_path.unlink()
            with patch.object(er.json, "loads", side_effect=RecursionError("synthetic access depth")):
                with self.assertRaisesRegex(er.ReviewError, "unknown or has expired"):
                    er.get_session_audio_path(directory, "review_1", "A", "p1")
                with self.assertRaisesRegex(er.ReviewError, "unknown or has expired"):
                    er.submit(directory, "voice_x", "review_1", "A", _fp())
            with patch.object(er.json, "loads", side_effect=RecursionError("synthetic prune depth")), \
                    patch("review_startup.record_failure") as diagnostic:
                self.assertEqual([], er.prune_sessions(directory, max_age_seconds=0))
            self.assertTrue(session_path.exists())
            self.assertTrue(any(call.args and call.args[0] == "review_session_prune_failed"
                                for call in diagnostic.call_args_list))

            store_path = Path(er._store_path(directory, "voice_x"))
            store_path.write_text('{"version": 1, "reviews": []}', encoding="utf-8")
            with patch.object(er.json, "loads", side_effect=RecursionError("synthetic store depth")):
                self.assertEqual([], er.list_reviews(directory, "voice_x"))

    def test_depth_boundary_and_brackets_inside_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "nested.json"

            def nested_payload(depth):
                return '{"a":' * depth + '1' + '}' * depth

            target.write_text(nested_payload(er.MAX_JSON_DEPTH), encoding="utf-8")
            parsed = er._read_json_file(str(target))
            self.assertIsInstance(parsed, dict)

            target.write_text(nested_payload(er.MAX_JSON_DEPTH + 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "depth"):
                er._read_json_file(str(target))

            # Array nesting obeys the exact same boundary, and many sibling arrays stay flat.
            target.write_text("[" * er.MAX_JSON_DEPTH + "1" + "]" * er.MAX_JSON_DEPTH, encoding="utf-8")
            self.assertIsInstance(er._read_json_file(str(target)), list)
            target.write_text("[" * (er.MAX_JSON_DEPTH + 1) + "1" + "]" * (er.MAX_JSON_DEPTH + 1), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "depth"):
                er._read_json_file(str(target))
            sibling_arrays = "[" + ",".join("[]" for _ in range(er.MAX_JSON_DEPTH + 10)) + "]"
            target.write_text(sibling_arrays, encoding="utf-8")
            self.assertEqual(er.MAX_JSON_DEPTH + 10, len(er._read_json_file(str(target))))

            # Escaped backslashes, escaped quotes, and many brackets inside strings
            # must not trigger false depth rejections.
            string_payload = json.dumps({
                "note": '\\"' + "[" * (er.MAX_JSON_DEPTH * 3) + "{" * (er.MAX_JSON_DEPTH * 3) + "\\\\",
                "other": 'a"b\\c',
            })
            target.write_text(string_payload, encoding="utf-8")
            self.assertEqual(json.loads(string_payload), er._read_json_file(str(target)))

            # Extra closing bracket is rejected.
            target.write_text("}", encoding="utf-8")
            with self.assertRaises(ValueError):
                er._read_json_file(str(target))

    def test_decision_journal_rejects_boolean_and_non_int_version_and_strict_types(self):
        with tempfile.TemporaryDirectory() as directory:
            pending_dir = Path(directory) / "_pending_decisions"
            pending_dir.mkdir(parents=True)
            path = pending_dir / "review_1.json"

            # Valid int version passes.
            valid = _valid_journal_document("review_1", "voice_x", version=er.STORE_VERSION)
            path.write_text(json.dumps(valid), encoding="utf-8")
            loaded = er._get_decision_journal(str(path))
            self.assertEqual(er.STORE_VERSION, loaded["version"])
            self.assertIs(type(loaded["version"]), int)

            # Boolean True (True == 1), False, float 1.0, string "1", and wrong int are rejected.
            for bad_version in (True, False, 1.0, "1", 0, 2, None, [1]):
                with self.subTest(version=bad_version):
                    doc = _valid_journal_document("review_1", "voice_x", version=bad_version)
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaisesRegex(er.ReviewError, "Pending review decision is invalid"):
                        er._get_decision_journal(str(path))

            # Non-bool record.blind (e.g. int 1 == True) or mismatched blind is rejected.
            doc = _valid_journal_document("review_1", "voice_x")
            doc["record"]["blind"] = 1
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(er.ReviewError, "record is invalid"):
                er._get_decision_journal(str(path))
            doc = _valid_journal_document("review_1", "voice_x")
            doc["record"]["blind"] = False
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(er.ReviewError, "record is invalid"):
                er._get_decision_journal(str(path))

            # Non-bool session.blind (even when record.blind matches bool(session.blind)) is rejected.
            for bad_blind in (1, 0, "false", "true", [1], None):
                with self.subTest(session_blind=bad_blind):
                    doc = _valid_journal_document("review_1", "voice_x")
                    doc["session"]["blind"] = bad_blind
                    doc["record"]["blind"] = bool(bad_blind)
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaisesRegex(er.ReviewError, "record is invalid"):
                        er._get_decision_journal(str(path))

            # None session build and automated remain valid when paired with empty dicts.
            for field in ("build", "automated"):
                with self.subTest(none_field=field):
                    doc = _valid_journal_document("review_1", "voice_x")
                    doc["session"][field] = None
                    doc["record"][field] = {}
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    self.assertEqual({}, er._get_decision_journal(str(path))["record"][field])

            # Float rating 3.0 in journal is rejected while _clean_rating(3.0) stays 3.
            doc = _valid_journal_document("review_1", "voice_x")
            doc["record"]["human"]["rating"] = 3.0
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaisesRegex(er.ReviewError, "rating is invalid"):
                er._get_decision_journal(str(path))
            self.assertEqual(3, er._clean_rating(3.0))

            # Out-of-range integer ratings in a journal are also rejected.
            for bad_int_rating in (0, 6, -1):
                with self.subTest(bad_int_rating=bad_int_rating):
                    doc = _valid_journal_document("review_1", "voice_x")
                    doc["record"]["human"]["rating"] = bad_int_rating
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaisesRegex(er.ReviewError, "between 1 and 5"):
                        er._get_decision_journal(str(path))

            # None rating in journal stays valid.
            doc = _valid_journal_document("review_1", "voice_x")
            doc["record"]["human"]["rating"] = None
            path.write_text(json.dumps(doc), encoding="utf-8")
            self.assertIsNone(er._get_decision_journal(str(path))["record"]["human"]["rating"])

            # Non-dict session/record build or automated are rejected.
            for field in ("build", "automated"):
                with self.subTest(field=field):
                    doc = _valid_journal_document("review_1", "voice_x")
                    doc["session"][field] = ["bad"]
                    doc["record"][field] = ["bad"]
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    with self.assertRaisesRegex(er.ReviewError, "record is invalid"):
                        er._get_decision_journal(str(path))

    def test_non_dict_audio_labels_metadata_and_review_fields_do_not_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            sessions_dir = Path(er._sessions_dir(directory))
            sessions_dir.mkdir(parents=True)
            now = datetime.datetime.now(datetime.timezone.utc).isoformat()

            def write_session(session_id, **overrides):
                doc = {
                    "session_id": session_id,
                    "adapter_id": "voice_x",
                    "candidate_id": "cand1",
                    "created_at": now,
                    "blind": True,
                    "labels": {"A": "production", "B": "candidate"},
                    "audio": {"A": {"p1": "/models/voice/p1.wav"}},
                    "fingerprint": _fp(),
                    "build": {},
                    "automated": {},
                }
                doc.update(overrides)
                (sessions_dir / f"{session_id}.json").write_text(json.dumps(doc), encoding="utf-8")

            # Non-dict audio, non-dict audio[label], non-str path, non-str label/probe_id.
            for case, audio_val in (
                ("list_audio", ["bad"]),
                ("int_audio", 123),
                ("list_label_map", {"A": ["bad"]}),
                ("int_path", {"A": {"p1": 123}}),
                ("empty_path", {"A": {"p1": ""}}),
            ):
                with self.subTest(audio_case=case):
                    write_session("review_audio", audio=audio_val)
                    with self.assertRaisesRegex(er.ReviewError, "Unknown review audio"):
                        er.get_session_audio_path(directory, "review_audio", "A", "p1")

            write_session("review_audio_ok")
            with self.assertRaisesRegex(er.ReviewError, "Unknown review audio"):
                er.get_session_audio_path(directory, "review_audio_ok", ["A"], "p1")
            with self.assertRaisesRegex(er.ReviewError, "Unknown review audio"):
                er.get_session_audio_path(directory, "review_audio_ok", "A", ["p1"])
            with self.assertRaisesRegex(er.ReviewError, "Invalid session id"):
                er.get_session_audio_path(directory, 123, "A", "p1")

            # Non-dict labels in submit (both "A" and "tie").
            for bad_labels in ("bad", ["bad"], 123, None):
                with self.subTest(bad_labels=bad_labels):
                    write_session("review_labels", labels=bad_labels)
                    for choice in ("A", "tie"):
                        with self.assertRaisesRegex(er.ReviewError, "labels are invalid"):
                            er.submit(directory, "voice_x", "review_labels", choice, _fp())

            # Non-dict build / automated or non-bool blind in submit.
            for field in ("build", "automated"):
                with self.subTest(bad_meta=field):
                    write_session("review_meta", **{field: ["bad"]})
                    with self.assertRaisesRegex(er.ReviewError, "metadata is invalid"):
                        er.submit(directory, "voice_x", "review_meta", "A", _fp())
            for bad_blind in (1, 0, "false", None):
                with self.subTest(bad_blind=bad_blind):
                    write_session("review_blind", blind=bad_blind)
                    with self.assertRaisesRegex(er.ReviewError, "metadata is invalid"):
                        er.submit(directory, "voice_x", "review_blind", "A", _fp())

            # Non-dict human, unhashable choice_role, non-dict review rows, non-str created_at.
            self.assertEqual(
                {"count": 1, "preferred_production": 0, "preferred_candidate": 0, "tie": 0, "latest_at": None},
                er.get_review_summary([{"human": 123}]),
            )
            self.assertEqual(
                {"count": 1, "preferred_production": 0, "preferred_candidate": 0, "tie": 0, "latest_at": None},
                er.get_review_summary([{"human": {"choice_role": ["production"]}, "created_at": 999}]),
            )
            self.assertEqual(
                {"count": 1, "preferred_production": 1, "preferred_candidate": 0, "tie": 0, "latest_at": now},
                er.get_review_summary([123, "bad", {"created_at": now, "human": {"choice_role": "production"}}]),
            )
            self.assertEqual(
                {"count": 0, "preferred_production": 0, "preferred_candidate": 0, "tie": 0, "latest_at": None},
                er.get_review_summary("not-a-list"),
            )
            self.assertEqual(
                {"count": 1, "preferred_production": 0, "preferred_candidate": 0, "tie": 1, "latest_at": now},
                er.get_review_summary(({"created_at": now, "human": {"choice_role": "tie"}},)),
            )

            # Store containing non-dict rows or non-list reviews in list_reviews, submit & cleanup.
            store_path = Path(er._store_path(directory, "voice_x"))
            store_path.write_text(json.dumps({
                "version": 1,
                "reviews": [123, "bad", {"id": "hr_1", "created_at": now, "human": {"choice_role": "tie"}}],
            }), encoding="utf-8")
            listed = er.list_reviews(directory, "voice_x")
            self.assertEqual(1, len(listed))
            self.assertEqual("hr_1", listed[0]["id"])
            extra_sess = _mk(directory, blind=False)
            er.submit(directory, "voice_x", extra_sess["session_id"], "A", _fp())
            raw_after_submit = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(2, len(raw_after_submit["reviews"]))
            self.assertTrue(all(isinstance(item, dict) for item in raw_after_submit["reviews"]))
            cleaned = er.cleanup(directory, "voice_x")
            self.assertEqual(2, cleaned["removed_count"])

            # cleanup directly on a store with mixed non-dict rows counts only dict reviews.
            store_path.write_text(json.dumps({
                "version": 1,
                "reviews": [123, "bad", {"id": "hr_only", "created_at": now, "human": {"choice_role": "tie"}}],
            }), encoding="utf-8")
            self.assertEqual(1, er.cleanup(directory, "voice_x")["removed_count"])

            for bad_reviews in (123, "hello", {"nested": True}):
                with self.subTest(bad_reviews=bad_reviews):
                    store_path.write_text(json.dumps({"version": 1, "reviews": bad_reviews}), encoding="utf-8")
                    self.assertEqual([], er.list_reviews(directory, "voice_x"))
                    result = er.cleanup(directory, "voice_x")
                    self.assertEqual(0, result["removed_count"])
                    self.assertGreater(result["freed_bytes"], 0)

            # evidence_fingerprint and create_session tolerate non-dict subfields cleanly.
            fp_bad = er.evidence_fingerprint(["bad"], {"evidence": 123})
            self.assertTrue(all(value is None for value in fp_bad.values()))
            fp_bad_prod = er.evidence_fingerprint({"evidence": 123}, ["bad"])
            self.assertTrue(all(value is None for value in fp_bad_prod.values()))
            sess = er.create_session(directory, "voice_x", "cand1", _fp(), [123, {"id": "p1", "text": "ok"}],
                                     {"production": ["bad"], "candidate": 42}, build="bad", blind=0)
            self.assertEqual([{"id": "p1", "text": "ok"}], sess["pairs"])
            self.assertIs(sess["blind"], False)
            saved_sess = json.loads((sessions_dir / f"{sess['session_id']}.json").read_text(encoding="utf-8"))
            self.assertIs(saved_sess["blind"], False)
            self.assertEqual({}, saved_sess["build"])
            sess_tuple = er.create_session(directory, "voice_x", "cand1", _fp(), ({"id": "p2", "text": "t"},),
                                           {"production": {}, "candidate": {}}, blind=False)
            self.assertEqual([{"id": "p2", "text": "t"}], sess_tuple["pairs"])
            sess_bad_pairs = er.create_session(directory, "voice_x", "cand1", _fp(), 123,
                                               {"production": {}, "candidate": {}}, blind=False)
            self.assertEqual([], sess_bad_pairs["pairs"])

    def test_file_safety_symlinks_fifos_byte_cap_nonfinite_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reviews = root / "reviews"
            pending_dir = reviews / "_pending_decisions"
            sessions_dir = Path(er._sessions_dir(str(reviews)))
            pending_dir.mkdir(parents=True)
            sessions_dir.mkdir(parents=True)

            # 1. Directory at journal, session, and store paths (runs on every OS).
            dir_journal = pending_dir / "review_dir.json"
            dir_journal.mkdir()
            with self.assertRaises(er.ReviewError):
                er._get_decision_journal(str(dir_journal))
            dir_journal.rmdir()

            dir_session = sessions_dir / "review_dir.json"
            dir_session.mkdir()
            with self.assertRaises(er.ReviewError):
                er.get_session_audio_path(str(reviews), "review_dir", "A", "p1")
            with patch("review_startup.record_failure") as diagnostic:
                self.assertEqual([], er.prune_sessions(str(reviews), max_age_seconds=0))
            self.assertTrue(dir_session.is_dir())
            self.assertTrue(any(call.args and call.args[0] == "review_session_prune_failed"
                                for call in diagnostic.call_args_list))
            dir_session.rmdir()

            dir_store = Path(er._store_path(str(reviews), "voice_dir"))
            dir_store.mkdir()
            with self.assertRaises(er.ReviewError):
                er.list_reviews(str(reviews), "voice_dir")
            with self.assertRaises(er.ReviewError):
                er.cleanup(str(reviews), "voice_dir")
            # Even if the path becomes non-regular after pending-decision recovery, cleanup refuses it.
            with patch.object(er, "_apply_pending_decisions", return_value={"version": 1, "reviews": []}):
                with self.assertRaisesRegex(er.ReviewError, "regular file"):
                    er.cleanup(str(reviews), "voice_dir")
            self.assertTrue(dir_store.is_dir())
            dir_store.rmdir()

            # TOCTOU ELOOP/ENXIO/EISDIR from open on a store path still raise ReviewError.
            eloop_store = Path(er._store_path(str(reviews), "voice_eloop"))
            eloop_store.write_text('{"version": 1, "reviews": []}', encoding="utf-8")
            for toctou_errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR):
                with self.subTest(toctou_errno=toctou_errno):
                    with patch.object(er.os, "open", side_effect=OSError(toctou_errno, "swapped")):
                        with self.assertRaisesRegex(er.ReviewError, "regular file"):
                            er.list_reviews(str(reviews), "voice_eloop")
            eloop_store.unlink()

            # 2. Leaf symlinks (valid target and broken target) when platform allows symlinks.
            outside = root / "outside.json"
            outside.write_text(json.dumps(_valid_journal_document("review_link", "voice_x")), encoding="utf-8")
            link_journal = pending_dir / "review_link.json"
            symlink_supported = False
            try:
                os.symlink(outside, link_journal)
                symlink_supported = True
            except OSError:
                symlink_supported = False
            if symlink_supported:
                with self.assertRaises(er.ReviewError):
                    er._get_decision_journal(str(link_journal))
                link_journal.unlink()

                broken_journal = pending_dir / "review_broken.json"
                os.symlink(root / "does_not_exist.json", broken_journal)
                with self.assertRaises(er.ReviewError):
                    er._get_decision_journal(str(broken_journal))
                broken_journal.unlink()

                link_store = Path(er._store_path(str(reviews), "voice_link"))
                os.symlink(outside, link_store)
                with self.assertRaises(er.ReviewError):
                    er.list_reviews(str(reviews), "voice_link")
                with self.assertRaises(er.ReviewError):
                    er.cleanup(str(reviews), "voice_link")
                with patch.object(er, "_apply_pending_decisions", return_value={"version": 1, "reviews": []}):
                    with self.assertRaisesRegex(er.ReviewError, "regular file"):
                        er.cleanup(str(reviews), "voice_link")
                self.assertTrue(link_store.is_symlink())
                link_store.unlink()

                link_session = sessions_dir / "review_link.json"
                os.symlink(outside, link_session)
                with self.assertRaises(er.ReviewError):
                    er.get_session_audio_path(str(reviews), "review_link", "A", "p1")
                with patch("review_startup.record_failure") as diagnostic:
                    self.assertEqual([], er.prune_sessions(str(reviews), max_age_seconds=0))
                self.assertTrue(link_session.is_symlink())
                self.assertTrue(any(call.args and call.args[0] == "review_session_prune_failed"
                                    for call in diagnostic.call_args_list))
                link_session.unlink()

            # 3. Real FIFO on POSIX plus cross-platform lstat/fstat non-regular + O_NOFOLLOW/O_NONBLOCK checks.
            if hasattr(os, "mkfifo"):
                fifo_journal = pending_dir / "review_fifo.json"
                os.mkfifo(fifo_journal)
                with self.assertRaises(er.ReviewError):
                    er._get_decision_journal(str(fifo_journal))
                fifo_journal.unlink()

                fifo_session = sessions_dir / "review_fifo.json"
                os.mkfifo(fifo_session)
                with self.assertRaises(er.ReviewError):
                    er.get_session_audio_path(str(reviews), "review_fifo", "A", "p1")
                with patch("review_startup.record_failure"):
                    self.assertEqual([], er.prune_sessions(str(reviews), max_age_seconds=0))
                self.assertTrue(fifo_session.exists())
                fifo_session.unlink()

                fifo_store = Path(er._store_path(str(reviews), "voice_fifo"))
                os.mkfifo(fifo_store)
                with self.assertRaises(er.ReviewError):
                    er.list_reviews(str(reviews), "voice_fifo")
                fifo_store.unlink()

            sample = pending_dir / "review_1.json"
            sample.write_text(json.dumps(_valid_journal_document("review_1", "voice_x")), encoding="utf-8")
            real_sample_st = os.lstat(sample)
            fake_fifo = os.stat_result((stat.S_IFIFO | 0o600, 0, 0, 1, 0, 0, 0, 0, 0, 0))
            same_id_fifo = os.stat_result((stat.S_IFIFO | 0o600, real_sample_st.st_ino, real_sample_st.st_dev,
                                           1, 0, 0, 0, 0, 0, 0))
            with patch.object(er.os, "lstat", return_value=fake_fifo), \
                    patch("builtins.open", side_effect=AssertionError("must not open non-regular file")):
                with self.assertRaises(er.ReviewError):
                    er._get_decision_journal(str(sample))
            with patch.object(er.os, "fstat", return_value=same_id_fifo):
                with self.assertRaises(er.ReviewError):
                    er._get_decision_journal(str(sample))

            seen_flags = []
            real_os_open = os.open

            def record_open(target, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_os_open(target, flags, *args, **kwargs)

            with patch.object(er.os, "open", side_effect=record_open):
                self.assertIsNotNone(er._get_decision_journal(str(sample)))
            self.assertEqual(1, len(seen_flags))
            self.assertEqual(os.O_RDONLY, seen_flags[0] & os.O_ACCMODE)
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags[0] & os.O_NONBLOCK)
            # Inode-swap TOCTOU (including half-zero st_ino and dev mismatch) must be rejected;
            # matching (dev, 0) remains accepted for volumes without file IDs.
            dev99_0 = os.stat_result((stat.S_IFREG | 0o600, 0, 99, 1, 0, 0, 12, 0, 0, 0))
            dev99_42 = os.stat_result((stat.S_IFREG | 0o600, 42, 99, 1, 0, 0, 12, 0, 0, 0))
            dev99_43 = os.stat_result((stat.S_IFREG | 0o600, 43, 99, 1, 0, 0, 12, 0, 0, 0))
            dev100_0 = os.stat_result((stat.S_IFREG | 0o600, 0, 100, 1, 0, 0, 12, 0, 0, 0))
            for before_st, after_st in ((dev99_42, dev99_43), (dev99_0, dev99_42),
                                        (dev99_42, dev99_0), (dev99_0, dev100_0)):
                with self.subTest(before_id=(before_st.st_dev, before_st.st_ino),
                                  after_id=(after_st.st_dev, after_st.st_ino)):
                    with patch.object(er.os, "lstat", return_value=before_st), \
                            patch.object(er.os, "fstat", return_value=after_st):
                        with self.assertRaisesRegex(er.ReviewError, "Could not read pending review decision"):
                            er._get_decision_journal(str(sample))
            with patch.object(er.os, "lstat", return_value=dev99_0), \
                    patch.object(er.os, "fstat", return_value=dev99_0):
                self.assertIsNotNone(er._get_decision_journal(str(sample)))
            sample.unlink()

            # 4. Byte cap exact boundary vs +1 byte, pre-read fstat cap, plus post-fstat growth.
            cap_file = root / "cap.json"
            exact_text = '{"a":"' + ("x" * 100) + '"}'
            cap_file.write_text(exact_text, encoding="utf-8")
            self.assertEqual({"a": "x" * 100}, er._read_json_file(str(cap_file), max_bytes=len(exact_text)))
            with self.assertRaisesRegex(ValueError, "byte limit"):
                er._read_json_file(str(cap_file), max_bytes=len(exact_text) - 1)
            cap_st = os.lstat(cap_file)
            oversized_st = os.stat_result((cap_st.st_mode, cap_st.st_ino, cap_st.st_dev,
                                           1, 0, 0, len(exact_text) + 1, 0, 0, 0))
            with patch.object(er.os, "fstat", return_value=oversized_st):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    er._read_json_file(str(cap_file), max_bytes=len(exact_text))
            real_fstat = os.fstat

            def grow_after_fstat(fd):
                st = real_fstat(fd)
                cap_file.write_text(exact_text + "  ", encoding="utf-8")
                return st

            with patch.object(er.os, "fstat", side_effect=grow_after_fstat):
                with self.assertRaisesRegex(ValueError, "byte limit"):
                    er._read_json_file(str(cap_file), max_bytes=len(exact_text))

            # 5. Non-finite JSON constants, float overflow (1e309), and duplicate keys
            # embedded inside an otherwise valid journal so rejection is proven by the parser.
            valid_base = _valid_journal_document("review_bad", "voice_x")
            valid_json = json.dumps(valid_base)
            for label, payload in (
                ("nan", valid_json.replace('"abc1234"', "NaN")),
                ("inf", valid_json.replace('"abc1234"', "Infinity")),
                ("neg_inf", valid_json.replace('"abc1234"', "-Infinity")),
                ("overflow_float", valid_json.replace('"abc1234"', "1e309")),
                ("neg_overflow_float", valid_json.replace('"abc1234"', "-1e309")),
                ("duplicate_keys", valid_json.replace('"version": 1', '"version": 2, "version": 1', 1)),
            ):
                with self.subTest(payload_case=label):
                    bad = pending_dir / "review_bad.json"
                    bad.write_text(payload, encoding="utf-8")
                    with self.assertRaisesRegex(er.ReviewError, "Could not read pending review decision"):
                        er._get_decision_journal(str(bad))
                    with self.assertRaises(ValueError):
                        er._read_json_file(str(bad))
                    bad.unlink()

            # Finite float remains accepted by _read_json_file.
            finite_file = root / "finite.json"
            finite_file.write_text('{"score": 0.75}', encoding="utf-8")
            self.assertEqual({"score": 0.75}, er._read_json_file(str(finite_file)))

    def test_prune_sessions_preserves_falsy_invalid_adapter_id(self):
        with tempfile.TemporaryDirectory() as directory:
            sessions_dir = Path(er._sessions_dir(directory))
            sessions_dir.mkdir(parents=True)
            old = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=8)).isoformat()
            for name, bad_adapter in (("empty.json", ""), ("bool_false.json", False), ("int_adapter.json", 123)):
                with self.subTest(name=name):
                    target = sessions_dir / name
                    target.write_text(json.dumps({"created_at": old, "adapter_id": bad_adapter}), encoding="utf-8")
                    preserved = target.read_bytes()
                    with patch("review_startup.record_failure") as diagnostic:
                        self.assertEqual([], er.prune_sessions(directory))
                    self.assertEqual(preserved, target.read_bytes())
                    self.assertEqual(1, sum(1 for call in diagnostic.call_args_list
                                            if call.args and call.args[0] == "review_session_prune_failed"))
                    target.unlink()
            # A session file that vanishes before open is skipped silently without logging failure.
            vanished = sessions_dir / "vanished.json"
            vanished.write_text("{}", encoding="utf-8")
            real_read = er._read_json_file

            def disappear(p, *args, **kwargs):
                if Path(p) == vanished:
                    raise FileNotFoundError(str(p))
                return real_read(p, *args, **kwargs)

            with patch.object(er, "_read_json_file", side_effect=disappear), \
                    patch("review_startup.record_failure") as diagnostic:
                self.assertEqual([], er.prune_sessions(directory))
            diagnostic.assert_not_called()


class ReviewPropertyTests(unittest.TestCase):
    @given(reviews=st.one_of(st.lists(_JSON_VALUES, max_size=8), _JSON_PRIMITIVES))
    @example([{"human": 123}])
    @example([{"human": {"choice_role": ["production"]}}])
    @example([123, "bad"])
    def test_get_review_summary_never_crashes_on_arbitrary_shapes(self, reviews):
        summary = er.get_review_summary(reviews)
        self.assertEqual(
            {"count", "preferred_production", "preferred_candidate", "tie", "latest_at"},
            set(summary.keys()),
        )
        expected_count = sum(1 for item in reviews if isinstance(item, dict)) if isinstance(reviews, (list, tuple)) else 0
        self.assertEqual(expected_count, summary["count"])
        total_tallied = summary["preferred_production"] + summary["preferred_candidate"] + summary["tie"]
        self.assertLessEqual(total_tallied, summary["count"])
        self.assertTrue(summary["latest_at"] is None or isinstance(summary["latest_at"], str))

    @given(version=_JSON_VALUES.filter(lambda value: type(value) is not int or value != er.STORE_VERSION))
    @example(True)
    @example(False)
    @example(1.0)
    def test_decision_journal_always_rejects_non_exact_store_version(self, version):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "_pending_decisions" / "review_1.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(_valid_journal_document("review_1", "voice_x", version=version)), encoding="utf-8")
            with self.assertRaises(er.ReviewError):
                er._get_decision_journal(str(path))

    @given(audio=_JSON_VALUES)
    @example(["bad"])
    @example({"A": ["bad"]})
    @example({"A": {"p1": 123}})
    def test_get_session_audio_path_only_returns_nonempty_str_or_review_error(self, audio):
        with tempfile.TemporaryDirectory() as directory:
            sessions_dir = Path(er._sessions_dir(directory))
            sessions_dir.mkdir(parents=True)
            doc = {
                "session_id": "review_prop",
                "adapter_id": "voice_x",
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "audio": audio,
            }
            (sessions_dir / "review_prop.json").write_text(json.dumps(doc), encoding="utf-8")
            expected = (
                audio["A"]["p1"]
                if isinstance(audio, dict)
                and isinstance(audio.get("A"), dict)
                and isinstance(audio["A"].get("p1"), str)
                and audio["A"]["p1"]
                else None
            )
            if expected is not None:
                self.assertEqual(expected, er.get_session_audio_path(directory, "review_prop", "A", "p1"))
            else:
                with self.assertRaises(er.ReviewError):
                    er.get_session_audio_path(directory, "review_prop", "A", "p1")


if __name__ == "__main__":
    unittest.main()
