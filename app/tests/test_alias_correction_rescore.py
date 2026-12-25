import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from experiments.alias_correction_rescore import (
    FRESH_LEDGER_SCOPE,
    build,
    main,
    rescore_document,
)
from experiments.private_data_guard import (
    PrivateInputUnavailableError,
    PrivateOutputPathError,
)
from experiments.scoring import alias_groups

REPO = Path(__file__).resolve().parents[2]
OLD_LEDGER = REPO / "ab_test_runtime" / "audit" / "alias_correction_rescore.json"
CURRENT_LEDGER = REPO / "ab_test_runtime" / "audit" / "alias_correction_rescore_current.json"


class AliasCorrectionRescoreTests(unittest.TestCase):
    def test_records_changed_score_without_mutating_artifact(self):
        groups = alias_groups({"aliases": [["MIRA", "MIRA VALE"]]})
        document = {
            "rows": [
                {
                    "id": "one",
                    "arm": "base",
                    "expected": "MIRA",
                    "predicted": "MIRA VALE",
                    "correct": False,
                },
                {
                    "id": "two",
                    "arm": "base",
                    "expected": "MIRA",
                    "predicted": "TALIA VALE",
                    "correct": False,
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "artifact.json")
            path.write_text(json.dumps(document), encoding="utf-8")
            result = rescore_document(
                path,
                groups,
                "MIRA",
                counts={"rows": 2, "correct": 0, "answered": 2},
            )
            self.assertEqual(1, result["changed_row_evaluations"])
            self.assertEqual(1, result["arms"]["base"]["new_correct"])
            self.assertNotIn("changed_ids", result)
            self.assertEqual(document, json.loads(path.read_text(encoding="utf-8")))

    def test_unrelated_rows_produce_no_ledger_entry(self):
        groups = alias_groups({"aliases": [["MIRA", "MIRA VALE"]]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "artifact.json")
            path.write_text(
                json.dumps({"rows": [{"expected": "TALIA", "predicted": "TALIA", "correct": True}]}),
                encoding="utf-8",
            )
            self.assertIsNone(rescore_document(path, groups, "MIRA"))

    def test_rescore_document_refuses_mismatched_counts_and_counts_only_input(self):
        groups = alias_groups({"aliases": [["MIRA", "MIRA VALE"]]})
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp, "raw.json")
            raw_path.write_text(
                json.dumps({"rows": [{"expected": "MIRA", "predicted": "MIRA VALE", "correct": False}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                rescore_document(
                    raw_path,
                    groups,
                    "MIRA",
                    counts={"rows": 5, "correct": 0, "answered": 1},
                )
            summary_path = Path(tmp, "summary.json")
            summary_path.write_text(
                json.dumps({"counts": {"rows": 1, "correct": 0, "answered": 1}}),
                encoding="utf-8",
            )
            with self.assertRaises(PrivateInputUnavailableError):
                rescore_document(summary_path, groups, "MIRA")

    def test_build_reads_tracked_summaries_and_private_mirror_without_leaking_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            source = root / "private_mirror"
            (repo / "ab_test_runtime" / "experiments").mkdir(parents=True)
            (source / "ab_test_runtime" / "experiments").mkdir(parents=True)
            rel = Path("ab_test_runtime/experiments/sample_run.json")
            (repo / rel).write_text(
                json.dumps({"counts": {"rows": 2, "correct": 0, "answered": 2}}),
                encoding="utf-8",
            )
            (source / rel).write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "id": "row-1",
                                "arm": "arm_alpha",
                                "expected": "MIRA",
                                "predicted": "MIRA VALE",
                                "correct": False,
                            },
                            {
                                "id": "row-2",
                                "arm": "arm_alpha",
                                "expected": "MIRA",
                                "predicted": "TALIA VALE",
                                "correct": False,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            fixture = root / "gold.json"
            fixture.write_text(
                json.dumps({"aliases": [["MIRA", "MIRA VALE"]]}),
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "add", str(rel)], cwd=repo, check=True)

            ledger = build(repo, fixture, "MIRA", source)
            self.assertEqual(FRESH_LEDGER_SCOPE, ledger["scope"])
            self.assertEqual(1, ledger["artifacts_changed"])
            self.assertEqual(1, ledger["row_evaluations_changed"])
            self.assertNotIn("correction", ledger)
            entry = ledger["artifacts"][0]
            self.assertEqual(rel.as_posix(), entry["artifact"])
            self.assertEqual(["arm_1"], list(entry["arms"]))
            self.assertNotIn("changed_ids", entry)
            self.assertNotIn("MIRA", json.dumps(ledger))

    def test_main_refuses_tracked_receipt_destination(self):
        with self.assertRaises(PrivateOutputPathError):
            main(
                [
                    "--fixture",
                    "/nonexistent/gold.json",
                    "--expected-name",
                    "MIRA",
                    "--source-root",
                    "/nonexistent/source",
                    "--receipt",
                    str(OLD_LEDGER),
                ]
            )

    def test_committed_ledgers_keep_snapshot_and_fresh_counts_without_labels(self):
        old_doc = json.loads(OLD_LEDGER.read_text(encoding="utf-8"))
        cur_doc = json.loads(CURRENT_LEDGER.read_text(encoding="utf-8"))

        self.assertEqual(100, old_doc["artifacts_changed"])
        self.assertEqual(899, old_doc["row_evaluations_changed"])
        self.assertEqual(100, len(old_doc["artifacts"]))
        self.assertNotIn("correction", old_doc)
        self.assertTrue(all("changed_ids" not in row for row in old_doc["artifacts"]))

        self.assertEqual(133, cur_doc["artifacts_changed"])
        self.assertEqual(1077, cur_doc["row_evaluations_changed"])
        self.assertEqual(133, len(cur_doc["artifacts"]))
        self.assertIn("not in the repository", cur_doc["scope"].lower())
        self.assertNotIn("correction", cur_doc)
        self.assertTrue(all("changed_ids" not in row for row in cur_doc["artifacts"]))
        for ledger in (old_doc, cur_doc):
            for entry in ledger["artifacts"]:
                self.assertEqual({"artifact", "changed_row_evaluations", "arms"}, set(entry))
                self.assertFalse(Path(entry["artifact"]).is_absolute())


if __name__ == "__main__":
    unittest.main()
