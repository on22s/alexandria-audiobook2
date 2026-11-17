"""Repeat accuracy includes gold lines lost before attribution."""
from tests.test_support import get_isolated_git_environment
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from generation_checkpoint_deltas import GenerationCheckpointDeltas

from tests.test_experiment_infra import stage_index_scripts

REPO = Path(__file__).resolve().parents[2]
SUBPROCESS_TIMEOUT_SECONDS = 30
sys.path.insert(0, str(REPO))
from tools.audit.pipeline_repeat_scoring import get_pipeline_repeat_scores


def get_fixture():
    gold = {"aliases": [["Alice", "Al"]], "entries": [
        {"id": i, "line": line, "expected_speaker": "Alice"}
        for i, line in enumerate(("Hello, world!", "Missing line", "Repeated line",
                                  "Unnamed line", "Merged line", "Wrong voice"))]}
    texts = ("Hello world", "Repeated line", "Repeated line", "Unnamed line",
             "Merged line plus more", "Wrong voice")
    checkpoint = {"segmented": [{"text": text} for text in texts],
                  "named": [{"text": text, "speaker": "AL" if i == 0 else "Bob"}
                            for i, text in enumerate(texts) if text != "Unnamed line"]}
    return checkpoint, gold


def index_pointer(root, name, target):
    """Register app/fixtures/NAME as a 120000 entry for TARGET and write it out.

    This is the core.symlinks=false checkout of a committed link, byte for byte:
    a small plain file holding the target name, plus the index entry that names
    that same text as a link.
    """
    relative = f"app/fixtures/{name}"
    blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=root,
                          input=target, check=True, capture_output=True,
                          text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment()).stdout.strip()
    subprocess.run(["git", "update-index", "--add", "--cacheinfo",
                    f"120000,{blob},{relative}"], cwd=root, check=True,
                   capture_output=True, timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
    (root / relative).write_text(target, encoding="utf-8")


class PipelineRepeatScoringTests(unittest.TestCase):
    def test_missing_unreadable_or_partial_inputs_preserve_saved_scores_then_complete_retry_succeeds(self):
        checkpoint, gold = get_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage_index_scripts(directory)
            fixtures = root / "app/fixtures"
            fixtures.mkdir()
            (fixtures / "attribution_gold_local_series_0103_provisional.json").write_text(json.dumps(gold))
            repeats = root / "ab_test_runtime/pipeline_repeats"
            repeats.mkdir(parents=True)
            audit = root / "ab_test_runtime/audit"
            audit.mkdir()
            for name in ("artifact_structural_audit", "legacy_attribution_audit"):
                (audit / (name + ".json")).write_text('{"artifacts": []}')
            score_path = repeats / "repeat_scores.json"
            first = repeats / "run1.json.threepass_checkpoint.json"
            second = repeats / "run2.json.threepass_checkpoint.json"
            prior = json.dumps({"rows": [{"artifact": first.name}, {"artifact": second.name}]}).encode()
            def run():
                return subprocess.run([sys.executable, str(root / "tools/audit/collect_results.py"),
                                       "--rescore-repeats"], cwd=root, capture_output=True,
                                      text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
            for mode in ("absent", "unreadable", "partial"):
                with self.subTest(mode=mode):
                    score_path.write_bytes(prior)
                    first.unlink(missing_ok=True); second.unlink(missing_ok=True)
                    if mode != "absent":
                        first.write_text(json.dumps(checkpoint))
                    if mode == "unreadable":
                        second.write_text("{not JSON")
                    result = run()
                    self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertEqual(prior, score_path.read_bytes())
            second.write_text(json.dumps(checkpoint))
            result = run()
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            rows = json.loads(score_path.read_text())["rows"]
            self.assertEqual({first.name, second.name}, {row["artifact"] for row in rows})
            self.assertTrue(all((row["n"], row["correct"]) == (6, 1) for row in rows))
            for name in ("RESULTS_INDEX.md", "results_index.csv"):
                self.assertNotIn(b"\r", (root / name).read_bytes(), name)

    def test_materialised_gold_pointer_scores_like_direct_json(self):
        checkpoint, gold = get_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage_index_scripts(directory)
            fixtures = root / "app/fixtures"
            fixtures.mkdir()
            (fixtures / "attribution_gold_local_series_0103.json").write_text(
                json.dumps(gold))
            subprocess.run(["git", "add", "app/fixtures/attribution_gold_local_series_0103.json"],
                           cwd=root, check=True, capture_output=True,
                           timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
            pointer = fixtures / "attribution_gold_local_series_0103_provisional.json"
            index_pointer(root, pointer.name, "attribution_gold_local_series_0103.json")
            repeats = root / "ab_test_runtime/pipeline_repeats"
            repeats.mkdir(parents=True)
            (repeats / "run1.json.threepass_checkpoint.json").write_text(
                json.dumps(checkpoint))
            audits = root / "ab_test_runtime/audit"
            audits.mkdir()
            for name in ("artifact_structural_audit", "legacy_attribution_audit"):
                (audits / (name + ".json")).write_text('{"artifacts": []}')

            def run():
                return subprocess.run(
                    [sys.executable, str(root / "tools/audit/collect_results.py"),
                     "--rescore-repeats"], cwd=root, capture_output=True,
                    text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())

            result = run()
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            scores = repeats / "repeat_scores.json"
            pointer_rows = json.loads(scores.read_text())["rows"]
            self.assertEqual([(row["n"], row["correct"]) for row in pointer_rows],
                             [(6, 1)])
            pointer.write_text(json.dumps(gold))
            result = run()
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual(pointer_rows, json.loads(scores.read_text())["rows"],
                             "the pointer and the plain fixture must score alike")

    def test_edited_or_unsafe_gold_pointer_preserves_saved_scores(self):
        checkpoint, gold = get_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage_index_scripts(directory)
            fixtures = root / "app/fixtures"
            fixtures.mkdir()
            repeats = root / "ab_test_runtime/pipeline_repeats"
            repeats.mkdir(parents=True)
            name = "run1.json.threepass_checkpoint.json"
            (repeats / name).write_text(json.dumps(checkpoint))
            audits = root / "ab_test_runtime/audit"
            audits.mkdir()
            for audit_name in ("artifact_structural_audit",
                               "legacy_attribution_audit"):
                (audits / (audit_name + ".json")).write_text('{"artifacts": []}')
            scores = repeats / "repeat_scores.json"
            prior = json.dumps({"rows": [{"artifact": name}]}).encode()
            cases = (
                ("edited", "attribution_gold_local_series_0103.json",
                 "attribution_gold_local_series_0103.json\n",
                 "is not the tracked link it claims to be"),
                ("unsafe", "../../outside.json", "../../outside.json",
                 "unsafe to follow"),
            )
            for case, indexed, observed, expected in cases:
                with self.subTest(case=case):
                    scores.write_bytes(prior)
                    pointer = fixtures / "attribution_gold_local_series_0103_provisional.json"
                    index_pointer(root, pointer.name, indexed)
                    pointer.write_text(observed)
                    result = subprocess.run(
                        [sys.executable, str(root / "tools/audit/collect_results.py"),
                         "--rescore-repeats"], cwd=root, capture_output=True,
                        text=True, timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
                    self.assertNotEqual(0, result.returncode,
                                        result.stdout + result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertIn("saved scores preserved", result.stderr)
                    self.assertEqual(prior, scores.read_bytes())

    def test_missing_duplicate_unnamed_merged_and_wrong_lines_are_in_denominator(self):
        checkpoint, gold = get_fixture()
        original = copy.deepcopy((checkpoint, gold))
        score = get_pipeline_repeat_scores(checkpoint, gold)
        self.assertEqual(score["scored"], {0: True, 1: False, 2: False,
                                           3: False, 4: False, 5: False})
        self.assertEqual((score["n"], score["correct"], score["matched"]), (6, 1, 2))
        self.assertEqual(score["accuracy_pct"], 16.7)
        self.assertEqual((checkpoint, gold), original)

    def test_duplicate_gold_ids_fail_loudly_and_empty_population_is_explicit(self):
        checkpoint, gold = get_fixture()
        gold["entries"][1]["id"] = 0
        with self.assertRaisesRegex(ValueError, "unique"):
            get_pipeline_repeat_scores(checkpoint, gold)
        self.assertEqual(get_pipeline_repeat_scores({}, {"entries": []})["n"], 0)
        self.assertEqual(get_pipeline_repeat_scores({}, {"entries": []})["accuracy_pct"], "")

    def test_native_collect_and_standalone_reports_use_full_gold_population(self):
        checkpoint, gold = get_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage_index_scripts(directory)
            fixtures = root / "app/fixtures"
            fixtures.mkdir()
            (fixtures / "attribution_gold_local_series_0103_provisional.json").write_text(json.dumps(gold))
            repeats = root / "ab_test_runtime/pipeline_repeats"
            repeats.mkdir(parents=True)
            (repeats / "run1.json.threepass_checkpoint.json").write_text(json.dumps(checkpoint))
            audit = root / "ab_test_runtime/audit"
            audit.mkdir()
            for name in ("artifact_structural_audit", "legacy_attribution_audit"):
                (audit / (name + ".json")).write_text('{"artifacts": []}')
            collector = subprocess.run([sys.executable, str(root / "tools/audit/collect_results.py"),
                                        "--rescore-repeats"], cwd=root, capture_output=True, text=True,
                                        timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
            self.assertEqual(collector.returncode, 0, collector.stdout + collector.stderr)
            row = json.loads((repeats / "repeat_scores.json").read_text())["rows"][0]
            self.assertEqual((row["n"], row["correct"], row["accuracy_pct"]), (6, 1, 16.7))
            writer = GenerationCheckpointDeltas(repeats / "run1.json.threepass_checkpoint.json")
            writer.save_checkpoint({"segmented": [], "named": []})
            writer.save_checkpoint(checkpoint)
            replayed = subprocess.run([sys.executable, str(root / "tools/audit/collect_results.py"),
                                       "--rescore-repeats"], cwd=root, capture_output=True, text=True,
                                       timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
            self.assertEqual(replayed.returncode, 0, replayed.stdout + replayed.stderr)
            row = json.loads((repeats / "repeat_scores.json").read_text())["rows"][0]
            self.assertEqual((row["n"], row["correct"], row["accuracy_pct"]), (6, 1, 16.7))
            shutil.copy2(REPO / "ab_test_runtime/pipeline_repeats/score_repeats.py", repeats)
            report = subprocess.run([sys.executable, str(repeats / "score_repeats.py")],
                                    cwd=root, capture_output=True, text=True,
                                    timeout=SUBPROCESS_TIMEOUT_SECONDS, env=get_isolated_git_environment())
            self.assertEqual(report.returncode, 0, report.stdout + report.stderr)
            self.assertRegex(report.stdout, r"run1\s+6\s+6\s+1\s+16\.67%")


if __name__ == "__main__":
    unittest.main()
