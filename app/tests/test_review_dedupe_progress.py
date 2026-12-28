"""The speaker alias-merge stage ("Merge duplicate character names") runs after
the review's last batch, makes its own model call, and must report that call's
progress instead of leaving the finished "Reviewing batch N/N" line as the
newest marker for however long the merge takes (#2037).

Synthetic labels and lines only.
"""
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import core
import generate_script
import review_script
import cliff_speaker_dedupe
from routers import script
from tests.frontend_source import build_frontend_js_dir
import badigadi_artifacts
import badigadi_llm
from tests.refactor_patch_helpers import patch_family


def _entries(*speakers):
    return [{"speaker": speaker, "text": "A line of dialogue."} for speaker in speakers]


def _client(content):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=MagicMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                      finish_reason="stop")],
            usage=None)))))


def _merge_lines(printed):
    return [line.strip() for line in printed
            if line.strip().startswith(core.SPEAKER_MERGE_MARKER)]


def _index(lines, fragment):
    return next(index for index, line in enumerate(lines) if fragment in line)


class DedupeStageLoggingTests(unittest.TestCase):
    """dedupe_speakers logs what it is doing, in order, on the review's own
    stdout path (which the task log and the downloadable review log carry)."""

    def _run(self, client, entries, **kwargs):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), \
             patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(self._tmp.name, "object.log"))):
            # What the review loop leaves as the newest marker before this stage.
            print("\nReviewing batch 5/5 (3 entries)...")
            result = review_script.dedupe_speakers(client, "model", entries, **kwargs)
        return result, printed.getvalue().splitlines()

    def _run_raising(self, error):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), \
             patch.object(cliff_speaker_dedupe, "call_llm_for_object", side_effect=error):
            print("\nReviewing batch 5/5 (3 entries)...")
            result = review_script.dedupe_speakers(_client("{}"), "model",
                                                  _entries("ALICE", "BETTY"))
        return result, printed.getvalue().splitlines()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_stage_call_and_summary_lines_print_in_order_after_the_last_batch(self):
        result, printed = self._run(_client('{"ALICE": "BETTY"}'),
                                    _entries("ALICE", "BETTY", "CAROL"))
        self.assertEqual({"ALICE": "BETTY"}, result[0])
        merge = _merge_lines(printed)
        self.assertEqual(4, len(merge), merge)
        self.assertEqual(0, _index(merge, "3 speaker label(s), 1 model call"))
        self.assertEqual(1, _index(merge, "call 1/1 - asking the model"))
        self.assertEqual(2, _index(merge, "call 1/1 finished in"))
        self.assertEqual(3, _index(merge, "1 label(s) merged, 1 entries updated in"))
        # Every merge line comes after the batch count it replaces.
        last_batch = _index(printed, "Reviewing batch 5/5")
        for fragment in ("asking the model", "finished in", "entries updated"):
            self.assertGreater(_index(printed, fragment), last_batch, printed)

    def test_exhausted_call_is_not_reported_as_an_empty_success(self):
        client = _client("{}")
        client.chat.completions.create.side_effect = RuntimeError("provider down")
        result, printed = self._run(client, _entries("ALICE", "BETTY"))
        self.assertEqual(({}, 0, []), result)
        merge = _merge_lines(printed)
        self.assertEqual(1, _index(merge, "call 1/1 - asking the model"))
        self.assertEqual(2, _index(merge, "call 1/1 finished in"))
        self.assertIn("no usable response - applying known aliases only", merge[2])
        self.assertNotIn("0 label(s) proposed", merge[2])
        self.assertEqual(3, _index(merge, "no duplicate names found"))

    def test_raising_call_reports_the_failure_and_falls_back_to_known_aliases(self):
        result, printed = self._run_raising(RuntimeError("unexpected payload"))
        self.assertEqual(({}, 0, []), result)
        merge = _merge_lines(printed)
        self.assertEqual(1, _index(merge, "call 1/1 - asking the model"))
        self.assertEqual(2, _index(merge, "call 1/1 failed after"))
        self.assertIn("RuntimeError: unexpected payload", merge[2])
        self.assertIn("applying known aliases only", merge[2])
        self.assertEqual(3, _index(merge, "no duplicate names found"))

    def test_no_duplicates_still_reports_the_outcome_and_duration(self):
        result, printed = self._run(_client("{}"), _entries("ALICE", "BETTY"))
        self.assertEqual(({}, 0, []), result)
        merge = _merge_lines(printed)
        self.assertEqual(4, len(merge), merge)
        self.assertIn("call 1/1 finished in", merge[2])
        self.assertIn("0 label(s) proposed", merge[2])
        self.assertIn("no duplicate names found in", merge[3])

    def test_one_label_prints_no_call_and_never_asks_the_model(self):
        client = _client("{}")
        result, printed = self._run(client, _entries("ALICE", "ALICE"))
        self.assertEqual(({}, 0, []), result)
        client.chat.completions.create.assert_not_called()
        merge = _merge_lines(printed)
        self.assertEqual(2, len(merge), merge)
        self.assertIn("1 speaker label(s), no model call needed", merge[0])
        self.assertIn("no duplicate names found", merge[1])
        self.assertFalse(any("asking the model" in line for line in merge), merge)

    def test_registry_target_stops_a_fold_only_hop(self):
        # r6 B2: JOSÉ is a target spelling in the registry, so main's key finds
        # it and dedupe must not move it onto JOSE's edge to BOB. Main kept
        # AL+JOSÉ together on JOSÉ and JOSE+BOB on BOB; so does this head.
        registry = Path(self._tmp.name) / "aliases.json"
        registry.write_text(json.dumps({"AL": "JOSÉ", "JOSE": "BOB"}),
                            encoding="utf-8")
        result, _ = self._run(_client("{}"),
                              _entries("AL", "JOSÉ", "JOSE", "BOB"),
                              registry_path=str(registry))
        self.assertEqual({"AL": "JOSÉ", "JOSE": "BOB"}, result[0])
        self.assertEqual({"AL": "JOSÉ", "JOSE": "BOB"},
                         json.loads(registry.read_text(encoding="utf-8")))

    def test_known_alias_prompt_uses_the_registry_source_for_a_target(self):
        # r6: the known-alias prompt is built with resolve_alias_source, so the
        # target JOSÉ is not moved onto JOSE's edge. A mutant that resolves the
        # prompt with the general label lookup puts JOSÉ -> BOB in it.
        registry = Path(self._tmp.name) / "aliases.json"
        registry.write_text(json.dumps({"AL": "JOSÉ", "JOSE": "BOB"}),
                            encoding="utf-8")
        seen = {}

        def fake_call(client, model, system, user, params, **kwargs):
            seen["user"] = user
            return {}

        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(cliff_speaker_dedupe, "call_llm_for_object",
                             side_effect=fake_call):
            review_script.dedupe_speakers(
                None, "model", _entries("AL", "JOSÉ", "JOSE", "BOB"),
                registry_path=str(registry))
        self.assertIn('"AL": "JOSÉ"', seen["user"])
        self.assertIn('"JOSE": "BOB"', seen["user"])
        self.assertNotIn('"JOSÉ": "BOB"', seen["user"])

    def test_known_alias_prompt_keeps_a_project_speaker_out_of_a_fold_edge(self):
        # gate-3 N1: the forced-map lookup passes the script's speakers as known
        # names, so JOSE is not pulled into JOSÉ's edge to BOB. A mutant that
        # drops `speakers` puts `"JOSE": "BOB"` in the model prompt.
        registry = Path(self._tmp.name) / "aliases.json"
        registry.write_text(json.dumps({"JOSÉ": "BOB"}), encoding="utf-8")
        seen = {}

        def fake_call(client, model, system, user, params, **kwargs):
            seen["user"] = user
            return {}

        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(cliff_speaker_dedupe, "call_llm_for_object",
                             side_effect=fake_call):
            review_script.dedupe_speakers(
                None, "model", _entries("JOSE", "JOSÉ", "BOB"),
                registry_path=str(registry))
        self.assertIn('"JOSÉ": "BOB"', seen["user"])
        self.assertNotIn('"JOSE": "BOB"', seen["user"])

    def test_removed_alias_guard_is_absorbed_by_the_human_key_guard(self):
        # gate-3 N1: dropping `speakers` from the removed-alias guard only makes
        # it skip a proposal the human-key guard drops anyway, so the survivor is
        # equivalent. The fold-collided human source still blocks the proposal.
        registry = Path(self._tmp.name) / "aliases.json"
        registry.write_text(json.dumps({"JOSÉ": "ANNA"}), encoding="utf-8")
        result, _ = self._run(_client('{"JOSE": "BOB"}'),
                              _entries("JOSE", "ANNA"),
                              registry_path=str(registry))
        self.assertEqual({}, result[0])
        self.assertEqual({"JOSÉ": "ANNA"},
                         json.loads(registry.read_text(encoding="utf-8")))

    def test_a_proposal_changes_only_the_roster_spelling_it_names(self):
        # rev5 N4 under the r6 fallback rule: a proposal for an exact roster
        # spelling changes that spelling only (one change, as on main). A
        # spelling only the fold links resolves to the roster spelling the fold
        # joins and is visible in the returned mapping (one change; main made
        # none because its key found no roster label). The rev5 sibling rename
        # is gone.
        result, _ = self._run(_client('{"JOSE": "ALICE"}'),
                              _entries("JOSÉ", "JOSE", "ALICE"))
        self.assertEqual({"JOSE": "ALICE"}, result[0])
        self.assertEqual(1, result[1])
        result, _ = self._run(_client('{"JOSÉ": "ALICE"}'),
                              _entries("JOSÉ", "JOSE", "ALICE"))
        self.assertEqual({"JOSÉ": "ALICE"}, result[0])
        self.assertEqual(1, result[1])
        result, _ = self._run(_client('{"Josè": "ALICE"}'),
                              _entries("JOSÉ", "JOSE", "ALICE"))
        self.assertEqual({"JOSE": "ALICE"}, result[0])
        self.assertEqual(1, result[1])


class ComputeEtaMergeStageTests(unittest.TestCase):
    def _eta(self, logs, **state):
        return core._compute_eta({"start_time": time.time() - 60, "logs": logs, **state})

    def test_merge_marker_wins_over_the_finished_review_batch_count(self):
        eta = self._eta(["Reviewing batch 5/5 (3 entries)...",
                         f"{core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model"])
        self.assertEqual(f"{core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model",
                         eta["progress"])
        self.assertEqual(1.0, eta["fraction"])
        # One model call of unknown length: no rate to estimate from, and a
        # 1.0 fraction would otherwise read as "about 0s left".
        self.assertIsNone(eta["eta_seconds"])

    def test_merge_stage_outcome_line_stays_current_progress(self):
        eta = self._eta(["Reviewing batch 5/5 (3 entries)...",
                         f"{core.SPEAKER_MERGE_MARKER} 2 label(s) merged, 9 entries "
                         "updated in 41.2s"])
        self.assertIn("2 label(s) merged", eta["progress"])
        self.assertIsNone(eta["eta_seconds"])

    def test_review_still_in_its_batch_loop_is_unaffected(self):
        eta = self._eta(["Reviewing batch 3/5 (3 entries)..."])
        self.assertEqual("3/5", eta["progress"])
        self.assertAlmostEqual(0.6, eta["fraction"])
        self.assertIsNotNone(eta["eta_seconds"])

    def test_batch_review_log_prefix_does_not_hide_the_merge_stage(self):
        eta = self._eta(["[2] Reviewing batch 5/5 (3 entries)...",
                         f"[2] {core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model"],
                        tasks=["one", "two"], current_task_idx=1)
        self.assertIn(f"{core.SPEAKER_MERGE_MARKER} call 1/1", eta["progress"])
        self.assertNotIn("5/5", eta["progress"])

    def test_batch_review_keeps_book_progress_and_its_eta(self):
        eta = self._eta(["--- [2/3] Reviewing 'book-two' ---",
                         "Reviewing batch 5/5 (3 entries)...",
                         f"{core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model"],
                        tasks=["one", "two", "three"], current_task_idx=1)
        self.assertIn("item 2/3", eta["progress"])
        self.assertIn(f"{core.SPEAKER_MERGE_MARKER} call 1/1", eta["progress"])
        self.assertIsNotNone(eta["eta_seconds"])


class MergeStageHintTests(unittest.TestCase):
    def test_stage_hint_picks_the_merge_line_over_the_finished_batch(self):
        self.assertEqual(
            f"{core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model"
            " · Retrying... (attempt 2 of 3)",
            script._stage_hint(["Reviewing batch 5/5 (3 entries)...",
                                f"{core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model",
                                "Retrying... (attempt 2 of 3)"]))

    def test_stage_hint_drops_the_review_batch_behind_the_merge_stage(self):
        self.assertEqual(f"{core.SPEAKER_MERGE_MARKER} 1 label(s) merged, 4 entries updated",
                         script._stage_hint(["Reviewing batch 5/5 (3 entries)...",
                                             f"{core.SPEAKER_MERGE_MARKER} 1 label(s) merged, "
                                             "4 entries updated"]))

    def test_stage_hint_recognises_the_merge_line_under_a_batch_log_prefix(self):
        self.assertEqual(f"{core.SPEAKER_MERGE_MARKER} call 1/1 - asking the model",
                         script._stage_hint(["[2] Reviewing batch 5/5 (3 entries)...",
                                             f"[2] {core.SPEAKER_MERGE_MARKER} call 1/1 "
                                             "- asking the model"]))

    def test_stage_hint_still_prefers_the_review_batch_while_reviewing(self):
        self.assertEqual("Reviewing batch 3/5 (3 entries)...",
                         script._stage_hint(["Reviewing batch 2/5 (3 entries)...",
                                             "Reviewing batch 3/5 (3 entries)..."]))


class FrontendActivityMarkerParityTests(unittest.TestCase):
    """One definition of the marker text: the JS regex literal is the one place
    it has to be repeated, so pin it to the Python constant (Rule 15)."""

    def test_activity_marker_literal_carries_the_python_marker(self):
        source = ((build_frontend_js_dir() / 'app-core.js')).read_text(
            encoding="utf-8")
        line = next(line for line in source.splitlines() if "const ACTIVITY_MARKER" in line)
        self.assertIn(core.SPEAKER_MERGE_MARKER + " ", line)


if __name__ == "__main__":
    unittest.main()
