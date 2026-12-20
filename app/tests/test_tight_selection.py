"""Synthetic selection collisions with real build receipts and identity hashes."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from experiments import build_tight_dataset as builder
import tight_selection as selection
from experiments import verify_adapter_identity as gate
from tests.test_identity_gate_completion import make_inputs, measured_document


class TightSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prefix = "a" * 60
        self.first, self.second = [self.root / (self.prefix + suffix + ".zip")
                                   for suffix in ("A", "B")]
        for archive in (self.first, self.second):
            archive.write_bytes(b"fixture")
        self.book = self.root / "Sample"
        self.legacy = self.prefix + "_s20260905"
        self.work = self.root / "tight_selection"
        self.gates = self.root / "experiments"
        self.gates.mkdir()

    def plan(self, archive=None, *, alias=None, seed=20260905, lines=6, arm="pair"):
        archive = archive or self.first
        result = selection.get_selection_plan(self.root, alias or archive.name, archive,
                                              self.book, seed, lines, arm)
        self.assertIsInstance(result, tuple)
        return result

    def record(self, tag, extra=(), lines=6):
        directory = self.work / tag
        directory.mkdir(parents=True)
        receipt = directory / "arms.json"
        arms = ("control", "tight", *extra)
        identity = selection.get_selection_input(self.first, self.book, 20260905)
        receipt.write_text(json.dumps({"seed": 20260905, "selection_input": identity,
                                       "arms": {arm: {} for arm in arms}}))
        for arm in arms:
            adapter, data = make_inputs(directory)
            data = data.rename(directory / arm)
            adapter = adapter.rename(data / "adapter")
            document = measured_document(adapter, data, [0.0 if arm == "tight" else 0.8] * lines)
            document["measurement"].update(requested_lines=lines,
                                            inputs=gate.get_identity_gate_inputs(adapter, data, lines))
            (self.gates / f"tight_gate__{tag}__{arm}.json").write_text(json.dumps(document))
        return receipt

    def test_keys_cover_complete_names_content_source_seed_and_line_count(self):
        key, pending = self.plan()
        self.assertEqual(("control", "tight"), pending)
        self.assertEqual((key, pending), self.plan(alias="../" + "語" * 300))
        self.assertRegex(key, r"^selection_[0-9a-f]{64}_6_s20260905$")
        self.assertLess(len(f"tight_gate__{key}__control.json"), 255)
        keys = {key, self.plan(self.second, alias=self.first.name)[0],
                self.plan(seed=20260906)[0], self.plan(lines=20)[0]}
        self.book = self.root / "Other"
        keys.add(self.plan()[0])
        self.first.write_bytes(b"new")
        keys.add(self.plan()[0])
        self.assertEqual(6, len(keys))

    def test_only_matching_history_can_skip_including_measured_zero(self):
        fresh, pending = self.plan(self.second)
        self.record(self.legacy, ("half", "middle"))
        for arm in ("pair", "half", "middle"):
            self.assertEqual((self.legacy, ()), self.plan(arm=arm))
        self.assertEqual((fresh, pending), self.plan(self.second, alias=self.first.name))
        self.assertEqual((fresh, ()), self.plan(self.second, arm="half"))
        self.assertEqual(("control", "tight"), self.plan(lines=20)[1])

    def test_missing_corrupt_and_ambiguous_receipts_cannot_select_a_score(self):
        fresh = self.plan()
        receipt = self.record(self.legacy)
        valid = receipt.read_text()
        doc = json.loads(valid)
        for bad in ("{", "null", "[]", "{}", '{"selection_input":"stale",' + valid[1:],
                    *(json.dumps(dict(doc, **edit)) for edit in (
                        {"selection_input": None}, {"arms": []}, {"arms": {"control": {}}},
                        {"seed": 20260905.0}, {"seed": 20260906}))):
            with self.subTest(bad=bad):
                receipt.write_text(bad)
                self.assertEqual(fresh, self.plan())
        receipt.unlink()
        self.assertEqual(fresh, self.plan())

    def test_stale_or_ambiguous_gate_never_authorizes_history(self):
        fresh = self.plan()
        self.record(self.legacy)
        artifact = self.gates / f"tight_gate__{self.legacy}__tight.json"
        original = artifact.read_text()
        for bad in ("{", '{"measurement":null,' + original[1:], '{"passed":true}'):
            artifact.write_text(bad)
            self.assertEqual(fresh, self.plan())
        artifact.write_text(original)
        (self.work / self.legacy / "tight/adapter/adapter_config.json").write_bytes(b"changed")
        self.assertEqual(fresh, self.plan())
        self.assertEqual(original, artifact.read_text())

    def test_resume_remeasures_only_invalid_arms_and_requires_tight_for_extensions(self):
        key, _ = self.plan()
        receipt = self.record(key)
        self.assertEqual((key, ()), self.plan())
        for arm in ("half", "middle"):
            self.assertEqual((key, (arm,)), self.plan(arm=arm))
        (self.work / key / "tight/val/clip_0.wav").unlink()
        self.assertEqual((key, ("tight",)), self.plan())
        self.assertEqual((key, ()), self.plan(arm="half"))
        incomplete = json.loads(receipt.read_text())
        del incomplete["arms"]["tight"]
        receipt.write_text(json.dumps(incomplete))
        with self.assertRaisesRegex(SystemExit, "Refusing unverified"):
            self.plan()
        receipt.write_text("{}")
        with self.assertRaisesRegex(SystemExit, "Refusing unverified"):
            self.plan()

    def test_builder_records_full_archive_receipt(self):
        with zipfile.ZipFile(self.first, "w") as archive:
            for i in range(3):
                archive.writestr(f"{i}.wav", bytes([i]))
        pool = [("sample", str(self.first), f"{i}.wav", np.array([1., 0.])) for i in range(3)]
        key = self.plan(seed=42)[0]
        output = self.work / key
        argv = ["build", "--trained-zip", str(self.first), "--source-dir", str(self.book),
                "--out", str(output), "--n", "2", "--held-out", "1", "--seed", "42"]
        with patch.object(sys, "argv", argv), patch.object(builder, "pool_from_book",
                return_value=(pool, "sample", [])), patch.object(builder, "texts_for", return_value={}):
            builder.main()
        selection.save_selection_input(self.root, key, self.first, self.book, 42, 6)
        with self.assertRaisesRegex(SystemExit, "relabel"):
            selection.save_selection_input(self.root, key, self.first, self.book, 42, 6)
        with self.assertRaisesRegex(SystemExit, "changed"):
            selection.save_selection_input(self.root, key, self.second, self.book, 42, 6)
        inputs = [self.first.name, self.book.name, hashlib.sha256(self.first.read_bytes()).hexdigest(), 42]
        doc = json.loads((output / "arms.json").read_text())
        self.assertEqual(hashlib.sha256(json.dumps(inputs).encode()).hexdigest(), doc.get("selection_input"))

    def test_all_five_chains_dispatch_only_pending_arms_under_the_planned_key(self):
        from tests.test_support import (copy_bash_fixture, get_bash_path, run_bash_fixture,
                                        write_python_bash_fixture)

        repo = Path(__file__).resolve().parents[2]
        runtime = self.root / "ab_test_runtime"
        runtime.mkdir()
        self.work = runtime / "tight_selection"
        self.gates = runtime / "experiments"
        self.gates.mkdir()
        library = self.root / "run_chains/lib"
        library.mkdir(parents=True)
        for helper in (repo / "run_chains/lib").glob("*.sh"):
            copy_bash_fixture(helper, library / helper.name)
        cache = self.root / "dedup_analysis/embeddings_cache.pkl"
        cache.parent.mkdir()
        cache.write_bytes(b"cache")
        (self.root / "_deduped").mkdir()
        self.first = self.first.rename(self.root / "_deduped" / self.first.name)
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": "old.zip"}]}))
        interpreter = self.root / "app/env/bin/python"
        interpreter.parent.mkdir(parents=True)
        write_python_bash_fixture(interpreter, """
import json, os, runpy, sys
if sys.argv[1] == '-c':
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
elif sys.argv[1] == 'app/tight_selection.py':
    sys.path.insert(0, os.path.dirname(os.environ["PLANNER"]))
    sys.argv = sys.argv[1:]
    runpy.run_path(os.environ['PLANNER'], run_name='__main__')
elif 'app/experiments/build_tight_dataset.py' in sys.argv:
    from pathlib import Path
    out = Path("ab_test_runtime/tight_selection") / Path(sys.argv[sys.argv.index("--out") + 1]).name
    out.mkdir(parents=True)
    (out / "arms.json").write_text(json.dumps({"seed": 20260906, "arms": {"control": {}, "tight": {}}}))
else:
    with open('calls', 'a') as log:
        print(json.dumps(sys.argv[1:]), file=log)
""")
        for lines in (6, 20):
            key = self.plan(lines=lines)[0]
            self.record(key, ("half", "middle"), lines)
            for arm in ("control", "half", "middle"):
                (self.gates / f"tight_gate__{key}__{arm}.json").write_text("stale")
        for name, lines, arm in (("tight_selection_finish_seed1_20260905", 6, "control"),
                                 ("tight_selection_wide_20260905", 20, "control"),
                                 ("tight_selection_wide_20260905b", 6, "control"),
                                 ("half_arm_20260905", 6, "half"),
                                 ("middle_arm_20260905", 6, "middle")):
            with self.subTest(chain=name):
                script = runtime / (name + ".sh")
                copy_bash_fixture(repo / "ab_test_runtime" / script.name, script)
                calls = self.root / "calls"
                calls.write_text("")
                result = run_bash_fixture([script], cwd=self.root, capture_output=True, text=True,
                                          timeout=30, env={**os.environ, "PLANNER": selection.__file__,
                                          "ALEXANDRIA_ZIPS_DIR": get_bash_path(self.root),
                                          "ALEXANDRIA_SIBLING_PYTHON": get_bash_path(interpreter)})
                self.assertEqual(0, result.returncode, result.stderr)
                commands = [json.loads(line) for line in calls.read_text().splitlines()]
                outputs = [Path(cmd[-1]).name for cmd in commands if "app/experiments/verify_adapter_identity.py" in cmd]
                key = self.plan(lines=lines)[0]
                self.assertEqual([f"tight_gate__{key}__{arm}.json"], outputs)
                if "wide" in name:
                    fresh = self.plan(seed=20260906, lines=lines)[0]
                    receipt = self.work / fresh / "arms.json"
                    self.assertTrue(receipt.exists())
                    self.assertEqual(selection.get_selection_input(self.first, self.book, 20260906),
                                     json.loads(receipt.read_text()).get("selection_input"))
