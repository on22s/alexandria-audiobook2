"""Synthetic selection collisions with real build receipts and identity hashes."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import wave
import zipfile

import numpy as np

from experiments import arm_audio_statistics as arm_stats
from experiments import build_tight_dataset as builder
from experiments import verify_adapter_identity as gate
import tight_selection as selection
from tests.test_identity_gate_completion import make_inputs, measured_document


def _write_long_wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(b"\x00\x10" * 4096)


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
        self.assertEqual(4, len(result))
        return result

    def record(self, tag, extra=(), lines=6, *, gate_tag=None, archive=None, seed=20260905,
               with_train=False):
        archive = archive or self.first
        directory = self.work / tag
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "arms.json"
        arms = ("control", "tight", *extra)
        identity = selection.get_selection_input(archive, self.book, seed)
        receipt.write_text(json.dumps({"seed": seed, "selection_input": identity,
                                       "arms": {arm: {} for arm in arms}}))
        output_tag = gate_tag or tag
        for arm in arms:
            arm_dir = directory / arm
            if arm_dir.exists():
                shutil.rmtree(arm_dir)
            adapter, data = make_inputs(directory)
            data = data.rename(arm_dir)
            adapter = adapter.rename(data / "adapter")
            if with_train:
                _write_long_wav(data / "train/clip_0.wav")
            document = measured_document(adapter, data, [0.0 if arm == "tight" else 0.8] * lines)
            document["measurement"].update(requested_lines=lines,
                                           inputs=gate.get_identity_gate_inputs(adapter, data, lines))
            (self.gates / f"tight_gate__{output_tag}__{arm}.json").write_text(json.dumps(document))
        return receipt

    def write_gate(self, build_tag, gate_tag, arm, lines):
        data = self.work / build_tag / arm
        adapter = data / "adapter"
        document = measured_document(adapter, data, [0.0 if arm == "tight" else 0.8] * lines)
        document["measurement"].update(requested_lines=lines,
                                       inputs=gate.get_identity_gate_inputs(adapter, data, lines))
        path = self.gates / f"tight_gate__{gate_tag}__{arm}.json"
        path.write_text(json.dumps(document))
        return path

    def test_keys_separate_gate_lengths_while_sharing_builds(self):
        build_key, gate_6, action, pending = self.plan()
        self.assertEqual("build", action)
        self.assertEqual(("control", "tight"), pending)
        self.assertEqual((build_key, gate_6, "build", pending), self.plan(alias="../" + "語" * 300))
        self.assertRegex(build_key, r"^selection_[0-9a-f]{64}_s20260905$")
        self.assertRegex(gate_6, r"^selection_[0-9a-f]{64}_l6_s20260905$")
        self.assertLess(len(f"tight_gate__{gate_6}__control.json"), 255)
        build_20, gate_20, action_20, pending_20 = self.plan(lines=20)
        self.assertEqual(build_key, build_20)
        self.assertNotEqual(gate_6, gate_20)
        self.assertRegex(gate_20, r"^selection_[0-9a-f]{64}_l20_s20260905$")
        self.assertEqual("build", action_20)
        self.assertEqual(("control", "tight"), pending_20)
        build_keys = {build_key, self.plan(self.second, alias=self.first.name)[0],
                      self.plan(seed=20260906)[0]}
        gate_keys = {gate_6, gate_20, self.plan(self.second, alias=self.first.name)[1],
                     self.plan(seed=20260906)[1]}
        self.book = self.root / "Other"
        other_build, other_gate, _, _ = self.plan()
        build_keys.add(other_build)
        gate_keys.add(other_gate)
        self.first.write_bytes(b"new")
        new_build, new_gate, _, _ = self.plan()
        build_keys.add(new_build)
        gate_keys.add(new_gate)
        self.assertEqual(5, len(build_keys))
        self.assertEqual(6, len(gate_keys))
        for bad_kwargs in ({"alias": "   "}, {"archive": self.root / "missing.zip"}, {"archive": self.root}):
            with self.subTest(bad=bad_kwargs):
                with self.assertRaises(selection.SelectionPlanError):
                    self.plan(**bad_kwargs)
        with self.assertRaises(selection.SelectionPlanError):
            selection.get_selection_input("", self.book, 20260905)
        with self.assertRaises(selection.SelectionPlanError):
            selection.get_selection_input(self.first, "   ", 20260905)

    def test_rejects_unsupported_selection_arm(self):
        with self.assertRaises(ValueError):
            self.plan(arm="invalid")

    def test_shared_build_reuses_dataset_across_gate_lengths_and_counts_once(self):
        build_key, gate_6, _, _ = self.plan(lines=6)
        _, gate_20, _, _ = self.plan(lines=20)
        self.record(build_key, lines=6, gate_tag=gate_6, with_train=True)
        self.assertEqual((build_key, gate_6, "reuse", ()), self.plan(lines=6))
        # Fresh builds require the measurement-keyed gate and never fall back to build_key.
        gate_6_ctrl = self.gates / f"tight_gate__{gate_6}__control.json"
        saved_ctrl = gate_6_ctrl.read_text()
        (self.gates / f"tight_gate__{build_key}__control.json").write_text(saved_ctrl)
        gate_6_ctrl.unlink()
        self.assertEqual((build_key, gate_6, "reuse", ("control",)), self.plan(lines=6))
        (self.gates / f"tight_gate__{build_key}__control.json").unlink()
        gate_6_ctrl.write_text(saved_ctrl)
        self.assertEqual((build_key, gate_20, "reuse", ("control", "tight")), self.plan(lines=20))
        for arm in ("control", "tight"):
            self.write_gate(build_key, gate_20, arm, 20)
        self.assertEqual((build_key, gate_20, "reuse", ()), self.plan(lines=20))
        self.assertEqual((build_key, gate_6, "reuse", ()), self.plan(lines=6))
        books = arm_stats.collect_books(str(self.work), ["control", "tight"], 1, np.random.default_rng(1))
        self.assertEqual([build_key], [row["tag"] for row in books])

    def test_matching_history_reuses_and_extends_without_clobbering_legacy_gates(self):
        fresh_2, gate_2, _, pending_2 = self.plan(self.second)
        _, gate_6, _, _ = self.plan(lines=6)
        _, gate_20, _, _ = self.plan(lines=20)
        self.record(self.legacy, lines=6)
        self.assertEqual((self.legacy, gate_6, "reuse", ()), self.plan(arm="pair", lines=6))
        self.assertEqual((self.legacy, gate_20, "reuse", ("control", "tight")), self.plan(arm="pair", lines=20))
        for arm in ("half", "middle"):
            self.assertEqual((self.legacy, gate_6, "build", (arm,)), self.plan(arm=arm, lines=6))
            self.assertEqual((self.legacy, gate_20, "reuse", ()), self.plan(arm=arm, lines=20))
        self.record(self.legacy, ("half", "middle"), lines=6, gate_tag=self.legacy)
        for arm in ("pair", "half", "middle"):
            self.assertEqual((self.legacy, gate_6, "reuse", ()), self.plan(arm=arm, lines=6))
        (self.gates / f"tight_gate__{self.legacy}__half.json").unlink()
        self.assertEqual((self.legacy, gate_6, "reuse", ("half",)), self.plan(arm="half", lines=6))
        self.write_gate(self.legacy, gate_6, "half", 6)
        self.assertEqual((self.legacy, gate_6, "reuse", ()), self.plan(arm="half", lines=6))
        self.assertEqual((fresh_2, gate_2, "build", pending_2), self.plan(self.second, alias=self.first.name))
        self.assertEqual((fresh_2, gate_2, "reuse", ()), self.plan(self.second, alias=self.first.name, arm="half"))
        shutil.rmtree(self.work / self.legacy / "tight")
        fresh_1, _, _, _ = self.plan()
        self.assertEqual((fresh_1, gate_6, "build", ("control", "tight")), self.plan())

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
        _, gate_6, _, _ = self.plan()
        self.record(self.legacy)
        artifact = self.gates / f"tight_gate__{self.legacy}__tight.json"
        original = artifact.read_text()
        for bad in ("{", '{"measurement":null,' + original[1:], '{"passed":true}'):
            artifact.write_text(bad)
            self.assertEqual((self.legacy, gate_6, "reuse", ("tight",)), self.plan())
            self.assertEqual((self.legacy, gate_6, "reuse", ()), self.plan(arm="half"))
        artifact.write_text(original)
        (self.work / self.legacy / "tight/adapter/adapter_config.json").write_bytes(b"changed")
        self.assertEqual((self.legacy, gate_6, "reuse", ("tight",)), self.plan())
        self.assertEqual((self.legacy, gate_6, "reuse", ()), self.plan(arm="half"))
        self.assertEqual(original, artifact.read_text())

    def test_resume_remeasures_only_invalid_arms_and_requires_tight_for_extensions(self):
        key, gate_6, _, _ = self.plan()
        receipt = self.record(key, gate_tag=gate_6)
        self.assertEqual((key, gate_6, "reuse", ()), self.plan())
        for arm in ("half", "middle"):
            self.assertEqual((key, gate_6, "build", (arm,)), self.plan(arm=arm))
        (self.work / key / "tight/val/clip_0.wav").unlink()
        self.assertEqual((key, gate_6, "reuse", ("tight",)), self.plan())
        self.assertEqual((key, gate_6, "reuse", ()), self.plan(arm="half"))
        incomplete = json.loads(receipt.read_text())
        del incomplete["arms"]["tight"]
        receipt.write_text(json.dumps(incomplete))
        with self.assertRaisesRegex(selection.SelectionPlanError, "Refusing unverified"):
            self.plan()
        receipt.write_text("{}")
        with self.assertRaisesRegex(selection.SelectionPlanError, "Refusing unverified"):
            self.plan()

    def test_staged_builder_publish_is_atomic_and_recovers_after_interrupt(self):
        with zipfile.ZipFile(self.first, "w") as archive:
            for i in range(3):
                archive.writestr(f"{i}.wav", bytes([i]))
        pool = [("sample", str(self.first), f"{i}.wav", np.array([1., 0.])) for i in range(3)]
        key, gate_key, action, pending = self.plan(seed=42)
        self.assertEqual(("build", ("control", "tight")), (action, pending))
        staging_root = self.work / ".staging"
        stage = staging_root / f"{key}.active"
        stale = staging_root / f"{key}.stale"
        other = staging_root / "other.active"
        other.mkdir(parents=True)
        stale.mkdir(parents=True)
        (stale / "leftover.txt").write_text("stale")
        argv = ["build", "--trained-zip", str(self.first), "--source-dir", str(self.book),
                "--out", str(stage), "--n", "2", "--held-out", "1", "--seed", "42"]
        with patch.object(sys, "argv", argv), patch.object(builder, "pool_from_book",
                return_value=(pool, "sample", [])), patch.object(builder, "texts_for", return_value={}):
            builder.main()
        # Before publish, the target directory is absent so retry recovers cleanly.
        self.assertFalse((self.work / key).exists())
        self.assertEqual((key, gate_key, "build", ("control", "tight")), self.plan(seed=42))
        selection.publish_selection_build(self.root, stage, key, self.first, self.book, 42)
        self.assertFalse(stage.exists())
        self.assertTrue(other.is_dir())
        self.assertTrue((stale / "leftover.txt").is_file())
        output = self.work / key
        inputs = [self.first.name, self.book.name, hashlib.sha256(self.first.read_bytes()).hexdigest(), 42]
        doc = json.loads((output / "arms.json").read_text())
        self.assertEqual(hashlib.sha256(json.dumps(inputs).encode()).hexdigest(), doc.get("selection_input"))
        self.assertEqual((key, gate_key, "reuse", ("control", "tight")), self.plan(seed=42))

        dup_stage = staging_root / f"{key}.dup"
        shutil.copytree(output, dup_stage)
        with self.assertRaisesRegex(selection.SelectionPlanError, "relabel"):
            selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)
        unstamped = json.loads((dup_stage / "arms.json").read_text())
        del unstamped["selection_input"]
        (dup_stage / "arms.json").write_text(json.dumps(unstamped))
        before = (output / "arms.json").read_bytes()
        selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)
        self.assertFalse(dup_stage.exists())
        self.assertTrue(other.is_dir())
        self.assertTrue((stale / "leftover.txt").is_file())
        self.assertEqual(before, (output / "arms.json").read_bytes())

        # The same winner can appear during the rename itself.
        shutil.copytree(output, dup_stage)
        (dup_stage / "arms.json").write_text(json.dumps(unstamped))
        winner = output.rename(staging_root / "winner")

        def lose_race(final):
            os.rename(winner, final)
            raise FileExistsError

        with patch.object(Path, "rename", side_effect=lose_race):
            try:
                selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)
            except selection.SelectionPlanError as error:
                self.fail(f"Rejected matching winner after rename race: {error}")
        self.assertFalse(dup_stage.exists())
        self.assertTrue(other.is_dir())
        self.assertTrue((stale / "leftover.txt").is_file())
        self.assertEqual(before, (output / "arms.json").read_bytes())
        shutil.copytree(output, dup_stage)
        (dup_stage / "arms.json").write_text(json.dumps(unstamped))
        (output / "arms.json").write_text(json.dumps(unstamped))
        with self.assertRaisesRegex(selection.SelectionPlanError, "overwrite"):
            selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)
        with self.assertRaisesRegex(selection.SelectionPlanError, "changed"):
            selection.publish_selection_build(self.root, dup_stage, key, self.second, self.book, 42)
        shutil.rmtree(dup_stage / "tight")
        with self.assertRaisesRegex(selection.SelectionPlanError, "Invalid staged"):
            selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)
        shutil.rmtree(output)
        (dup_stage / "tight").mkdir()
        unstamped = json.loads((dup_stage / "arms.json").read_text())
        unstamped.pop("selection_input", None)
        (dup_stage / "arms.json").write_text(json.dumps(unstamped))
        with patch.object(Path, "rename", side_effect=OSError("boom")):
            with self.assertRaises((OSError, selection.SelectionPlanError)) as failure:
                selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)
            self.assertIsInstance(failure.exception, selection.SelectionPlanError)
            self.assertRegex(str(failure.exception), "Failed to publish")
            self.assertIsInstance(failure.exception.__cause__, OSError)

    def test_extension_build_action_and_prepare_recovery(self):
        key, gate_6, _, _ = self.plan()
        receipt = self.record(key, ("half", "middle"), gate_tag=gate_6)
        self.assertEqual((key, gate_6, "reuse", ()), self.plan(arm="half"))
        self.assertEqual((key, gate_6, "reuse", ()), self.plan(arm="middle"))

        # Partial half build: directory + gate exist, arms.json entry missing.
        doc = json.loads(receipt.read_text())
        del doc["arms"]["half"]
        receipt.write_text(json.dumps(doc))
        self.assertEqual((key, gate_6, "build", ("half",)), self.plan(arm="half"))
        selection.prepare_extension_build(self.root, key, self.first, self.book, 20260905, "half")
        self.assertFalse((self.work / key / "half").exists())
        self.assertTrue((self.work / key / "tight").is_dir())

        # Stale middle entry: arms.json entry exists, middle directory missing.
        shutil.rmtree(self.work / key / "middle")
        self.assertEqual((key, gate_6, "build", ("middle",)), self.plan(arm="middle"))
        selection.prepare_extension_build(self.root, key, self.first, self.book, 20260905, "middle")
        repaired = json.loads(receipt.read_text())
        self.assertNotIn("middle", repaired["arms"])
        self.assertEqual(selection.get_selection_input(self.first, self.book, 20260905),
                         repaired["selection_input"])

        # Non-directory leftover at extension path is unlinked cleanly.
        (self.work / key / "half").write_text("stray")
        selection.prepare_extension_build(self.root, key, self.first, self.book, 20260905, "half")
        self.assertFalse((self.work / key / "half").exists())

        with self.assertRaises(ValueError):
            selection.prepare_extension_build(self.root, key, self.first, self.book, 20260905, "control")
        with self.assertRaisesRegex(selection.SelectionPlanError, "Refusing unverified"):
            selection.prepare_extension_build(self.root, key, self.second, self.book, 20260905, "half")
        shutil.rmtree(self.work / key / "control")
        with self.assertRaisesRegex(selection.SelectionPlanError, "Refusing unverified"):
            selection.prepare_extension_build(self.root, key, self.first, self.book, 20260905, "half")

    def test_gate_replacement_between_reads_cannot_supply_a_score(self):
        tag = self.legacy
        _, gate_6, _, _ = self.plan()
        self.record(tag)
        self.assertEqual(0.8, selection._get_measured_score(self.root, tag, gate_6, "control", 6, check_legacy=True))

        def replace_gate(path, *args):
            doc = json.loads(path.read_text())
            doc.update(ecapa_scores=[0.7] * 6, median_ecapa=0.7)
            path.write_text(json.dumps(doc))
            return gate.get_completed_identity_gate(path, *args)

        with patch.object(selection, "get_completed_identity_gate", side_effect=replace_gate):
            self.assertIsNone(selection._get_measured_score(self.root, tag, gate_6, "control", 6, check_legacy=True))
        self.assertEqual(0.7, selection._get_measured_score(self.root, tag, gate_6, "control", 6, check_legacy=True))

    def test_unreadable_measurement_evidence_leaves_its_arm_pending(self):
        tag, gate_6, _, _ = self.plan()
        self.record(tag, gate_tag=gate_6)
        metadata = self.work / tag / "control/val/metadata.jsonl"
        artifact = self.gates / f"tight_gate__{gate_6}__control.json"
        original = json.loads(artifact.read_text())
        huge = dict(original, threshold=10**400)
        for path, bad in ((artifact, None), (artifact, "[" * 3000),
                          (artifact, json.dumps(huge)), (metadata, "{}"), (metadata, "null")):
            with self.subTest(path=path.name, value=str(bad)[:20]):
                previous = path.read_bytes()
                if bad is None:
                    path.unlink()
                else:
                    path.write_text(bad)
                try:
                    self.assertEqual((tag, gate_6, "reuse", ("control",)), self.plan())
                except (KeyError, OSError, TypeError, OverflowError, RecursionError) as exc:
                    self.fail(f"Unreadable evidence escaped the planner: {exc}")
                finally:
                    path.write_bytes(previous)
        self.assertEqual((tag, gate_6, "reuse", ()), self.plan())

    def test_bad_build_receipts_preserve_the_reason_for_refusal(self):
        tag, gate_6, _, _ = self.plan()
        path = self.record(tag, gate_tag=gate_6)
        doc = json.loads(path.read_text())
        for edit, reason in (({"selection_input": "other"}, "selection inputs do not match"),
                             ({"arms": {"tight": {}}}, "invalid selection build")):
            path.write_text(json.dumps(dict(doc, **edit)))
            with self.assertRaises(selection.SelectionPlanError) as refusal:
                self.plan()
            self.assertIn(tag, str(refusal.exception))
            self.assertEqual(reason, str(refusal.exception.__cause__))
        path.write_text(json.dumps(doc))
        shutil.rmtree(self.work / tag / "tight")
        with self.assertRaises(selection.SelectionPlanError) as refusal:
            self.plan()
        self.assertEqual("missing selection arm directory", str(refusal.exception.__cause__))
        (self.work / tag / "tight").mkdir()
        path.write_text(json.dumps(dict(doc, seed=True)))
        with self.assertRaisesRegex(ValueError, "invalid selection build"):
            selection.read_selection_build(path, 1)
        path.unlink()
        legacy = self.record(self.legacy)
        legacy.write_text("[" * 3000)
        try:
            with self.assertRaisesRegex(selection.SelectionPlanError, "Refusing unverified"):
                self.plan()
        except RecursionError as exc:
            self.fail(f"Malformed history blocked the fresh directory check: {exc}")

    def test_cli_subcommands_exit_codes_and_output_contract(self):
        runtime = self.root / "ab_test_runtime"
        runtime.mkdir()
        self.work = runtime / "tight_selection"
        self.gates = runtime / "experiments"
        self.gates.mkdir()
        alias = "Mix-42.zip"
        tag = "Mix_42_s20260905"
        self.record(tag)
        _, gate_1, _, _ = self.plan(self.first)
        key_2, gate_2, _, _ = self.plan(self.second)
        for archive, arm, expected in (
            (self.first, "pair", f"{tag} {gate_1} reuse"),
            (self.first, "half", f"{tag} {gate_1} build half"),
            (self.second, "half", f"{key_2} {gate_2} reuse"),
            (self.second, "pair", f"{key_2} {gate_2} build control tight"),
        ):
            result = subprocess.run(
                [sys.executable, selection.__file__, "plan", alias, str(archive),
                 str(self.book), "20260905", "6", arm],
                cwd=self.root, text=True, capture_output=True, timeout=10,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual(expected, result.stdout.strip())

        missing = subprocess.run(
            [sys.executable, selection.__file__, "plan", alias, str(self.root / "absent.zip"),
             str(self.book), "20260905", "6", "pair"],
            cwd=self.root, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(2, missing.returncode)
        self.assertIn("Cannot read trained archive", missing.stderr)
        self.assertNotIn("Traceback", missing.stderr)

        bad_cmd = subprocess.run(
            [sys.executable, selection.__file__, "unknown"],
            cwd=self.root, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(1, bad_cmd.returncode)
        self.assertIn("unsupported command", bad_cmd.stderr)

    def _setup_chain_fixture(self):
        from tests.test_support import copy_bash_fixture, write_python_bash_fixture

        repo = Path(__file__).resolve().parents[2]
        runtime = self.root / "ab_test_runtime"
        runtime.mkdir(exist_ok=True)
        self.work = runtime / "tight_selection"
        self.gates = runtime / "experiments"
        self.gates.mkdir(exist_ok=True)
        library = self.root / "run_chains/lib"
        library.mkdir(parents=True, exist_ok=True)
        for helper in (repo / "run_chains/lib").glob("*.sh"):
            copy_bash_fixture(helper, library / helper.name)
        cache = self.root / "dedup_analysis/embeddings_cache.pkl"
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(b"cache")
        deduped = self.root / "_deduped"
        deduped.mkdir(exist_ok=True)
        if self.first.parent != deduped:
            self.first = self.first.rename(deduped / self.first.name)
        if self.second.parent != deduped:
            self.second = self.second.rename(deduped / self.second.name)
        interpreter = self.root / "app/env/bin/python"
        interpreter.parent.mkdir(parents=True, exist_ok=True)
        write_python_bash_fixture(interpreter, """
import json, os, runpy, sys
from pathlib import Path
if sys.argv[1] == '-c':
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
elif sys.argv[1] == 'app/tight_selection.py':
    if sys.argv[2] == os.environ.get('FAILED_COMMAND'):
        sys.exit(int(os.environ['COMMAND_RC']))
    if os.environ.get('FAIL_PUBLISH') == '1' and len(sys.argv) > 2 and sys.argv[2] == 'publish':
        sys.stderr.write('simulated publish stop\\n')
        sys.exit(2)
    if os.environ.get('CRASH_PLAN') == '1' and len(sys.argv) > 2 and sys.argv[2] == 'plan':
        sys.exit(7)
    if os.environ.get('RACE_CAMPAIGN') == 'wide' and len(sys.argv) > 2 and sys.argv[2] == 'publish' and '_s20260905.' in sys.argv[3]:
        import time
        Path('wide-staged').touch()
        deadline = time.monotonic() + 15
        while not Path('wide-release').is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
    sys.path.insert(0, os.path.dirname(os.environ['PLANNER']))
    sys.argv = sys.argv[1:]
    runpy.run_path(os.environ['PLANNER'], run_name='__main__')
elif os.environ.get('FAIL_BUILD') and 'build_' in sys.argv[2]:
    sys.exit(72)
elif os.environ.get('REAL_BUILD') and 'build_' in sys.argv[2]:
    import errno
    app = Path(os.environ['PLANNER']).parent
    script = app.parent / sys.argv[2]
    sys.argv = [str(script), *sys.argv[3:], '--n', '2', '--held-out', '1']
    if script.name == 'build_half_arm.py':
        sys.argv.extend(['--full-n', '2'])
    if os.environ.get('REAL_BUILD') == 'interrupt':
        def interrupt(doc, stream, **kwargs):
            stream.write('{"seed":')
            stream.flush()
            raise OSError('interrupted')
        json.dump = interrupt
    if os.environ.get('REAL_BUILD') == 'cross_device':
        def fail_replace(*args):
            raise OSError(errno.EXDEV, 'cross-device')
        os.replace = fail_replace
    runpy.run_path(str(script), run_name='__main__')
elif 'app/experiments/build_tight_dataset.py' in sys.argv:
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    seed = int(sys.argv[sys.argv.index('--seed') + 1])
    for arm in ('control', 'tight'):
        (out / arm / 'val').mkdir(parents=True, exist_ok=True)
        (out / arm / 'val/metadata.jsonl').write_text('{"audio_filepath":"val/clip_0.wav","text":"hi"}\\n')
        (out / arm / 'val/clip_0.wav').write_bytes(b'wav')
    (out / 'arms.json').write_text(json.dumps({'seed': seed, 'arms': {'control': {}, 'tight': {}}}))
    with open('calls', 'a') as log:
        print(json.dumps(sys.argv[1:]), file=log)
elif 'app/experiments/build_half_arm.py' in sys.argv or 'app/experiments/build_middle_arm.py' in sys.argv:
    arm = 'half' if 'app/experiments/build_half_arm.py' in sys.argv else 'middle'
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    receipt = out / 'arms.json'
    doc = json.loads(receipt.read_text())
    should_build = (arm not in doc.get('arms', {}) or not (out / arm).is_dir()) if arm == 'half' else (arm not in doc.get('arms', {}))
    if should_build:
        (out / arm / 'val').mkdir(parents=True, exist_ok=True)
        (out / arm / 'val/metadata.jsonl').write_text('{"audio_filepath":"val/clip_0.wav","text":"hi"}\\n')
        (out / arm / 'val/clip_0.wav').write_bytes(b'wav')
        doc.setdefault('arms', {})[arm] = {'clips': 100}
        receipt.write_text(json.dumps(doc))
    with open('calls', 'a') as log:
        print(json.dumps(sys.argv[1:]), file=log)
elif 'app/train_lora.py' in sys.argv:
    out = Path(sys.argv[sys.argv.index('--output_dir') + 1])
    if os.environ.get('FAIL_TRAIN') == '1':
        out.mkdir(parents=True, exist_ok=True)
        (out / 'adapter_model.safetensors').write_bytes(b'partial')
        sys.exit(1)
    if os.environ.get('INCOMPLETE_TRAIN') == '1':
        out.mkdir(parents=True, exist_ok=True)
        (out / 'adapter_model.safetensors').write_bytes(b'partial')
        with open('calls', 'a') as log:
            print(json.dumps(sys.argv[1:]), file=log)
        sys.exit(0)
    data_dir = Path(sys.argv[sys.argv.index('--data_dir') + 1])
    if (os.environ.get('RACE_CAMPAIGN') == 'finish'
            and data_dir.name == 'control'
            and data_dir.parent.name.endswith('_s20260905')):
        import time
        Path('finish-training').touch()
        deadline = time.monotonic() + 15
        while not Path('finish-release').is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
    out.mkdir(parents=True, exist_ok=True)
    tag_bytes = os.environ.get('RACE_CAMPAIGN', 'adapter').encode()
    (out / 'adapter_model.safetensors').write_bytes(tag_bytes)
    (out / 'adapter_config.json').write_text('{}')
    (out / 'training_meta.json').write_text('{}')
    (out / 'ref_sample.wav').write_bytes(b'wav')
    with open('calls', 'a') as log:
        print(json.dumps(sys.argv[1:]), file=log)
elif 'app/experiments/verify_adapter_identity.py' in sys.argv and os.environ.get('REAL_GATE') == '1':
    sys.path.insert(0, os.path.dirname(os.environ['PLANNER']))
    from experiments import verify_adapter_identity as gate
    adapter = Path(sys.argv[sys.argv.index('--adapter') + 1])
    dataset = Path(sys.argv[sys.argv.index('--dataset') + 1])
    lines = int(sys.argv[sys.argv.index('--lines') + 1])
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    doc = {
        'adapter': os.path.relpath(adapter, gate.REPO),
        'median_ecapa': 0.75, 'lines': lines, 'generation_failures': 0,
        'threshold': 0.45, 'passed': True, 'ecapa_scores': [0.75] * lines,
        'measurement': {'schema_version': 1, 'requested_lines': lines, 'seed': 1234,
                        'inputs': gate.get_identity_gate_inputs(adapter, dataset, lines)},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc))
    with open('calls', 'a') as log:
        print(json.dumps(sys.argv[1:]), file=log)
else:
    with open('calls', 'a') as log:
        print(json.dumps(sys.argv[1:]), file=log)
""")
        return repo, runtime, interpreter

    def _run_chain(self, repo, runtime, interpreter, name, extra_env=None):
        from tests.test_support import copy_bash_fixture, get_bash_path, run_bash_fixture

        script = runtime / (name + ".sh")
        copy_bash_fixture(repo / "ab_test_runtime" / script.name, script)
        # Keep each runner's logs private, including concurrent test processes.
        script.write_text(script.read_text().replace('"/tmp/', '"$R/'), newline="\n")
        calls = self.root / "calls"
        calls.write_text("")
        env = {**os.environ, "PLANNER": selection.__file__,
               "ALEXANDRIA_ZIPS_DIR": get_bash_path(self.root),
               "ALEXANDRIA_SIBLING_PYTHON": get_bash_path(interpreter)}
        if extra_env:
            env.update(extra_env)
        result = run_bash_fixture([script], cwd=self.root, capture_output=True, text=True,
                                  timeout=30, env=env)
        commands = [json.loads(line) for line in calls.read_text().splitlines() if line]
        return result, commands

    def _assert_gate_paths(self, result, commands, expected):
        calls = [cmd for cmd in commands if "app/experiments/verify_adapter_identity.py" in cmd]
        self.assertEqual(len(expected), len(calls))
        for cmd, (build, gate_key, arm, lines) in zip(calls, expected, strict=True):
            data = self.work / build / arm
            log = {"half": f"half_{gate_key}", "middle": f"mid_{gate_key}"}.get(arm, f"tw_{gate_key}_{arm}")
            self.assertTrue((self.root / f"{log}_gate.log").exists())
            self.assertIn(f"GATE  {gate_key}/{arm} rc=0", result.stdout)
            self.assertEqual(data, Path(cmd[cmd.index("--dataset") + 1]))
            self.assertEqual(data / "adapter", Path(cmd[cmd.index("--adapter") + 1]))
            self.assertEqual(str(lines), cmd[cmd.index("--lines") + 1])
            self.assertEqual(self.gates / f"tight_gate__{gate_key}__{arm}.json",
                             Path(cmd[cmd.index("--out") + 1]))

    def _assert_train_hyperparams(self, commands):
        train_calls = [cmd for cmd in commands if "app/train_lora.py" in cmd]
        self.assertTrue(train_calls)
        for cmd in train_calls:
            self.assertEqual("6", cmd[cmd.index("--epochs") + 1])
            self.assertEqual("1e-06", cmd[cmd.index("--lr") + 1])
            self.assertEqual("64", cmd[cmd.index("--lora_r") + 1])
            self.assertEqual("128", cmd[cmd.index("--lora_alpha") + 1])
            self.assertEqual("8", cmd[cmd.index("--gradient_accumulation_steps") + 1])

    def test_all_five_chains_dispatch_exact_campaign_arms_and_share_builds(self):
        repo, runtime, interpreter = self._setup_chain_fixture()
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": "old.zip"}]}))

        build_5, gate_5_6, _, _ = self.plan(lines=6)
        _, gate_5_20, _, _ = self.plan(lines=20)
        self.record(build_5, ("half", "middle"), lines=6, gate_tag=gate_5_6)

        # Pair chains with both control and tight stale while half/middle are valid.
        for name, lines in (("tight_selection_finish_seed1_20260905", 6),
                            ("tight_selection_wide_20260905", 20),
                            ("tight_selection_wide_20260905b", 6)):
            with self.subTest(chain=name):
                gate_5 = gate_5_20 if lines == 20 else gate_5_6
                if lines == 6:
                    for arm in ("control", "tight"):
                        (self.gates / f"tight_gate__{gate_5}__{arm}.json").write_text("stale")
                result, commands = self._run_chain(repo, runtime, interpreter, name)
                self.assertEqual(0, result.returncode, result.stderr)
                expected = [(build_5, gate_5, arm, lines) for arm in ("control", "tight")]
                if "wide" in name:
                    build_6, gate_6, _, _ = self.plan(seed=20260906, lines=lines)
                    expected.extend((build_6, gate_6, arm, lines) for arm in ("control", "tight"))
                    receipt = self.work / build_6 / "arms.json"
                    self.assertTrue(receipt.exists())
                    self.assertEqual(selection.get_selection_input(self.first, self.book, 20260906),
                                     json.loads(receipt.read_text()).get("selection_input"))
                self._assert_gate_paths(result, commands, expected)
                builds = [cmd for cmd in commands if "app/experiments/build_tight_dataset.py" in cmd]
                # wide builds seed 20260906 once; wideb reuses that shared build directory.
                expected_builds = 1 if name == "tight_selection_wide_20260905" else 0
                self.assertEqual(expected_builds, len(builds))

        # Restore valid pair gates on seed 20260905; test half and middle isolation.
        for arm in ("control", "tight", "half", "middle"):
            self.write_gate(build_5, gate_5_6, arm, 6)
        for name, ext in (("half_arm_20260905", "half"), ("middle_arm_20260905", "middle")):
            with self.subTest(chain=name, case="extension_only"):
                (self.gates / f"tight_gate__{gate_5_6}__{ext}.json").write_text("stale")
                result, commands = self._run_chain(repo, runtime, interpreter, name)
                self.assertEqual(0, result.returncode, result.stderr)
                self._assert_gate_paths(result, commands, [(build_5, gate_5_6, ext, 6)])
                self.assertFalse(any("build_" in " ".join(cmd) for cmd in commands))
                self.write_gate(build_5, gate_5_6, ext, 6)
            with self.subTest(chain=name, case="pair_stale_extension_valid"):
                (self.gates / f"tight_gate__{gate_5_6}__control.json").write_text("stale")
                result, commands = self._run_chain(repo, runtime, interpreter, name)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual([], commands)
                self.write_gate(build_5, gate_5_6, "control", 6)

    def test_all_five_chains_pass_configured_training_hyperparams(self):
        repo, runtime, interpreter = self._setup_chain_fixture()
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": self.first.name}]}))
        for name, ext in (
            ("tight_selection_finish_seed1_20260905", None),
            ("tight_selection_wide_20260905", None),
            ("tight_selection_wide_20260905b", None),
            ("half_arm_20260905", "half"),
            ("middle_arm_20260905", "middle"),
        ):
            with self.subTest(chain=name):
                if self.work.exists():
                    shutil.rmtree(self.work)
                for path in self.gates.glob("*.json"):
                    path.unlink()
                if ext is not None:
                    self.record(self.legacy)
                result, commands = self._run_chain(repo, runtime, interpreter, name)
                self.assertEqual(0, result.returncode, result.stderr)
                self._assert_train_hyperparams(commands)

    def test_chains_recover_interrupts_extend_history_repair_partials_and_continue_past_missing(self):
        repo, runtime, interpreter = self._setup_chain_fixture()

        # 1. Interrupted publish leaves no unverified build directory; retry succeeds (finish and wideb).
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": "first.zip"}]}))
        build_1, gate_1, _, _ = self.plan(self.first)
        for pair_chain in ("tight_selection_finish_seed1_20260905", "tight_selection_wide_20260905b"):
            with self.subTest(interrupt_chain=pair_chain):
                if self.work.exists():
                    shutil.rmtree(self.work)
                for p in self.gates.glob("*.json"):
                    p.unlink()
                result, commands = self._run_chain(repo, runtime, interpreter, pair_chain,
                                                   extra_env={"FAIL_PUBLISH": "1"})
                self.assertEqual(1, result.returncode)
                self.assertFalse((self.work / build_1).exists())
                self.assertGreaterEqual(sum("build_tight_dataset.py" in " ".join(cmd) for cmd in commands), 1)
                result, commands = self._run_chain(repo, runtime, interpreter, pair_chain)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertTrue((self.work / build_1 / "arms.json").is_file())
                expected_gates = [f"tight_gate__{gate_1}__control.json", f"tight_gate__{gate_1}__tight.json"]
                if "wide" in pair_chain:
                    _, gate_1_s2, _, _ = self.plan(self.first, seed=20260906)
                    expected_gates.extend([f"tight_gate__{gate_1_s2}__control.json",
                                           f"tight_gate__{gate_1_s2}__tight.json"])
                self.assertEqual(
                    expected_gates,
                    [Path(cmd[-1]).name for cmd in commands if "verify_adapter_identity.py" in " ".join(cmd)],
                )

        # 2. Partial extension (dir without arms.json entry) and missing dir with stale entry both rebuild.
        self.record(build_1, ("half", "middle"), lines=6, gate_tag=gate_1)
        receipt = self.work / build_1 / "arms.json"
        for ext_chain, ext in (("half_arm_20260905", "half"), ("middle_arm_20260905", "middle")):
            with self.subTest(partial_ext=ext):
                doc = json.loads(receipt.read_text())
                self.assertIn(ext, doc["arms"])
                del doc["arms"][ext]
                receipt.write_text(json.dumps(doc))
                stray = self.work / build_1 / ext / "stale_partial.txt"
                stray.write_text("stale")
                result, commands = self._run_chain(repo, runtime, interpreter, ext_chain)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertTrue(any(f"build_{ext}_arm.py" in " ".join(cmd) for cmd in commands))
                self.assertIn(ext, json.loads(receipt.read_text())["arms"])
                self.assertFalse(stray.exists())
            with self.subTest(missing_dir_ext=ext):
                self.assertTrue((self.work / build_1 / ext).is_dir())
                shutil.rmtree(self.work / build_1 / ext)
                result, commands = self._run_chain(repo, runtime, interpreter, ext_chain)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertTrue(any(f"build_{ext}_arm.py" in " ".join(cmd) for cmd in commands))
                self.assertTrue((self.work / build_1 / ext).is_dir())

        # 3. Verified legacy pair extends cleanly via half_arm and middle_arm.
        shutil.rmtree(self.work / build_1)
        for p in self.gates.glob("*.json"):
            p.unlink()
        self.record(self.legacy, lines=6)
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": self.first.name}]}))
        result, commands = self._run_chain(repo, runtime, interpreter, "tight_selection_finish_seed1_20260905")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual([], commands)
        for name, ext in (("half_arm_20260905", "half"), ("middle_arm_20260905", "middle")):
            stray = self.work / self.legacy / ext / "partial"
            stray.parent.mkdir()
            stray.touch()
            result, commands = self._run_chain(repo, runtime, interpreter, name)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertFalse(stray.exists())
            self.assertTrue(any(f"build_{ext}_arm.py" in " ".join(cmd) for cmd in commands))
            self.assertEqual([f"tight_gate__{gate_1}__{ext}.json"],
                             [Path(cmd[-1]).name for cmd in commands if "verify_adapter_identity.py" in " ".join(cmd)])

        # 4. Missing archive on row 1 reports a readable failure and still dispatches row 2 across all 5 chains.
        build_2, gate_2_6, _, _ = self.plan(self.second, lines=6)
        _, gate_2_20, _, _ = self.plan(self.second, lines=20)
        self.record(build_2, ("half", "middle"), lines=6, gate_tag=gate_2_6, archive=self.second)
        (runtime / "tight_selection_books.json").write_text(json.dumps({"books": [
            {"dataset": "absent.zip", "book": self.book.name, "tag": "absent.zip"},
            {"dataset": self.second.name, "book": self.book.name, "tag": self.second.name},
        ]}))
        for name, expected_outputs in (
            ("tight_selection_finish_seed1_20260905", [f"tight_gate__{gate_2_6}__control.json"]),
            ("tight_selection_wide_20260905", [f"tight_gate__{gate_2_20}__control.json",
                                               f"tight_gate__{gate_2_20}__tight.json"]),
            ("tight_selection_wide_20260905b", [f"tight_gate__{gate_2_6}__control.json"]),
            ("half_arm_20260905", [f"tight_gate__{gate_2_6}__half.json"]),
            ("middle_arm_20260905", [f"tight_gate__{gate_2_6}__middle.json"]),
        ):
            with self.subTest(missing_row_chain=name):
                for arm in ("control", "tight", "half", "middle"):
                    self.write_gate(build_2, gate_2_6, arm, 6)
                if name in ("tight_selection_finish_seed1_20260905", "tight_selection_wide_20260905b"):
                    (self.gates / f"tight_gate__{gate_2_6}__control.json").write_text("stale")
                elif name == "half_arm_20260905":
                    (self.gates / f"tight_gate__{gate_2_6}__half.json").write_text("stale")
                elif name == "middle_arm_20260905":
                    (self.gates / f"tight_gate__{gate_2_6}__middle.json").write_text("stale")
                if "wide" in name:
                    build_2_s2, gate_2_s2, _, _ = self.plan(self.second, seed=20260906,
                                                            lines=20 if name.endswith("20260905") else 6)
                    self.record(build_2_s2, lines=20 if name.endswith("20260905") else 6,
                                gate_tag=gate_2_s2, archive=self.second, seed=20260906)
                result, commands = self._run_chain(repo, runtime, interpreter, name)
                self.assertEqual(1, result.returncode)
                self.assertIn("Cannot read trained archive", result.stderr)
                self.assertIn("planner error", result.stderr)
                self.assertIn("FAILED ROWS:", result.stderr)
                outputs = [Path(cmd[-1]).name for cmd in commands if "verify_adapter_identity.py" in " ".join(cmd)]
                self.assertEqual(expected_outputs, outputs)

        # 5. Unexpected non-2 planner crash stops immediately without running row 2 across all 5 chains.
        for crash_chain in ("tight_selection_finish_seed1_20260905", "tight_selection_wide_20260905",
                            "tight_selection_wide_20260905b", "half_arm_20260905", "middle_arm_20260905"):
            with self.subTest(crash_chain=crash_chain):
                result, commands = self._run_chain(repo, runtime, interpreter, crash_chain,
                                                   extra_env={"CRASH_PLAN": "1"})
                self.assertEqual(7, result.returncode)
                self.assertEqual([], commands)

    def test_empty_lists_malformed_rows_and_failed_builders(self):
        fixture = self._setup_chain_fixture()
        listing = fixture[1] / "tight_selection_books.json"
        for name in ("tight_selection_finish_seed1_20260905", "tight_selection_wide_20260905",
                     "tight_selection_wide_20260905b", "half_arm_20260905", "middle_arm_20260905"):
            with self.subTest(chain=name):
                listing.write_text('{"books":[]}')
                result, commands = self._run_chain(*fixture, name)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertIn("datasets: 0", result.stdout)
                self.assertIn("ALL DONE", result.stdout)
                self.assertEqual([], commands)
                listing.write_text('{"books":[{"dataset":"a.zip"}]}')
                result, commands = self._run_chain(*fixture, name)
                self.assertNotEqual(0, result.returncode)
                self.assertNotIn("ALL DONE", result.stdout)
                self.assertEqual([], commands)
                listing.write_text(json.dumps({"books": [{"dataset": self.first.name, "book": self.book.name}]}))
                if not name.startswith("tight_selection"):
                    self.record(self.legacy)
                result, commands = self._run_chain(*fixture, name, {"FAIL_BUILD": "1"})
                self.assertEqual(1, result.returncode)
                self.assertIn("rc=72", result.stdout)
                self.assertNotIn("ALL DONE", result.stdout)
                self.assertEqual([], commands)
                self.assertEqual([], list(self.work.glob(".staging/*")))

    def test_publication_and_preparation_failures_stop_before_training(self):
        fixture = self._setup_chain_fixture()
        (fixture[1] / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name}]}))
        for name in ("tight_selection_finish_seed1_20260905", "tight_selection_wide_20260905",
                     "tight_selection_wide_20260905b", "half_arm_20260905", "middle_arm_20260905"):
            command = "publish" if name.startswith("tight_selection") else "prepare"
            if command == "prepare":
                self.record(self.legacy)
            for rc in (2, 7):
                with self.subTest(chain=name, rc=rc):
                    result, calls = self._run_chain(*fixture, name, {"FAILED_COMMAND": command,
                                                                    "COMMAND_RC": str(rc)})
                    self.assertEqual(1 if rc == 2 else rc, result.returncode)
                    self.assertNotIn("ALL DONE", result.stdout)
                    if rc == 2:
                        self.assertIn(f"{command} error", result.stderr)
                        self.assertIn("FAILED ROWS:", result.stderr)
                    expected = (2 if rc == 2 and "wide" in name else 1) if command == "publish" else 0
                    self.assertEqual(expected, len(calls))
                    self.assertTrue(all("app/experiments/build_tight_dataset.py" in cmd for cmd in calls))
                    self.assertEqual([], list(self.work.glob(".staging/*")))

    def _make_historical_pair(self):
        fixture = self._setup_chain_fixture()
        runtime = fixture[1]
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": "Old-tag.zip"}]}))
        self.book.mkdir()
        wav = self.root / "tone.wav"
        _write_long_wav(wav)
        clips = [f"clip{i}.wav" for i in range(5)]
        rows = [json.dumps({"start": i, "end": i + 0.5, "text": f"Line {i}",
                            "audio_filepath": f"train/{clip}"}) for i, clip in enumerate(clips)]
        with zipfile.ZipFile(self.book / "Volume.zip", "w") as volume:
            volume.writestr("train/metadata.jsonl", "\n".join(rows))
            for clip in clips:
                volume.write(wav, "train/" + clip)
        with zipfile.ZipFile(self.first, "w") as archive:
            archive.writestr("metadata.jsonl", rows[0])
        cache = self.root / "dedup_analysis/embeddings_cache.pkl"
        cache.write_bytes(pickle.dumps({"Volume": ([[1., i / 2000] for i in range(5)], clips)}))
        old = self.work / "Old_tag_s20260905"
        # The pre-fix runner called this unchanged builder directly, without stamping.
        argv = ["build", "--trained-zip", str(self.first), "--source-dir", str(self.book),
                "--embeddings", str(cache), "--out", str(old), "--n", "2", "--held-out", "1",
                "--seed", "20260905"]
        with patch.object(sys, "argv", argv):
            builder.main()
        key, gate_key, action, _ = self.plan(alias="Old-tag.zip")
        self.assertEqual("build", action)
        result, commands = self._run_chain(*fixture, "tight_selection_finish_seed1_20260905",
                                           {"REAL_BUILD": "1"})
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertTrue((self.work / key / "arms.json").exists())
        self._assert_gate_paths(result, commands, [(key, gate_key, arm, 6) for arm in ("control", "tight")])
        return fixture, old, key, gate_key

    def test_reader_counts_only_identical_unstamped_history_once(self):
        _, old, key, _ = self._make_historical_pair()
        receipt = old / "arms.json"
        history = json.loads(receipt.read_text())
        self.assertNotIn("selection_input", history)

        def tags():
            books = arm_stats.collect_books(self.work, ["control", "tight"], 1, np.random.default_rng(1))
            return sorted(row["tag"] for row in books)

        self.assertEqual([key], tags())
        both = sorted([old.name, key])
        fresh = self.work / key / "arms.json"
        new = json.loads(fresh.read_text())
        self.assertEqual(old.name, new["legacy_tag"])
        for edit in ({"selection_input": "wrong"}, {"legacy_tag": "absent"}):
            fresh.write_text(json.dumps(dict(new, **edit)))
            self.assertEqual(both, tags())
        fresh.write_text(json.dumps(new))
        for edit in ({"selection_input": "different"}, {"seed": 20260906}):
            receipt.write_text(json.dumps(dict(history, **edit)))
            self.assertEqual(both, tags())
        receipt.write_text("bad json")
        self.assertEqual(both, tags())
        receipt.write_text(json.dumps(history))
        extra = old / "control/train/extra"
        extra.touch()
        self.assertEqual(both, tags())
        extra.unlink()
        for arm in ("control", "tight"):
            clip = old / arm / "train/train_0001.wav"
            audio = clip.read_bytes()
            clip.write_bytes(audio[:-2] + b"xy")
            self.assertEqual(both, tags())
            clip.write_bytes(audio)
        for directory in (old, self.work / key):
            shutil.copytree(directory / "control", directory / "half")
        self.assertEqual([key], tags())
        (old / "half/train/metadata.jsonl").write_text("different")
        extended = arm_stats.collect_books(self.work, ["tight", "half"], 1, np.random.default_rng(1))
        self.assertEqual(both, sorted(row["tag"] for row in extended))

    def test_interrupted_extension_preserves_pair_and_retries(self):
        fixture, _, key, gate_key = self._make_historical_pair()
        receipt = self.work / key / "arms.json"
        for arm in ("control", "tight"):
            self.write_gate(key, gate_key, arm, 6)
        for arm in ("half", "middle"):
            name = f"{arm}_arm_20260905"
            before = receipt.read_bytes()
            for failure in ("interrupt", "cross_device"):
                with self.subTest(arm=arm, failure=failure):
                    result, commands = self._run_chain(*fixture, name, {"REAL_BUILD": failure})
                    self.assertEqual(1, result.returncode)
                    self.assertNotIn("ALL DONE", result.stdout)
                    self.assertEqual([], commands)
                    self.assertEqual(before, receipt.read_bytes())
                    self.assertEqual([], list(receipt.parent.glob(".tmp_*.json")))
                    self.assertTrue((receipt.parent / arm / "train").is_dir())
                    result, commands = self._run_chain(*fixture, "tight_selection_finish_seed1_20260905")
                    self.assertEqual(0, result.returncode, result.stderr)
                    self.assertEqual([], commands)
            result, commands = self._run_chain(*fixture, name, {"REAL_BUILD": "1"})
            self.assertEqual(0, result.returncode, result.stderr)
            updated = json.loads(receipt.read_bytes())
            self.assertEqual(20260905, updated.get("seed"))
            self.assertEqual(selection.get_selection_input(self.first, self.book, 20260905),
                             updated.get("selection_input"))
            self.assertEqual("Old_tag_s20260905", updated.get("legacy_tag"))
            self.assertIn("control", updated.get("arms", {}))
            self.assertIn("tight", updated.get("arms", {}))
            self.assertIn(arm, updated.get("arms", {}))
            self.assertIn(f"{arm}_provenance", updated)
            if arm == "middle":
                self.assertIn("overlap_middle_tight", updated)
                self.assertIn("overlap_middle_control", updated)
            self._assert_gate_paths(result, commands, [(key, gate_key, arm, 6)])

    def test_each_pair_campaign_publishes_from_a_clean_root(self):
        fixture = self._setup_chain_fixture()
        (fixture[1] / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name, "tag": "Alias.zip"}]}))
        for name, lines in (("tight_selection_finish_seed1_20260905", 6),
                            ("tight_selection_wide_20260905", 20),
                            ("tight_selection_wide_20260905b", 6)):
            with self.subTest(chain=name):
                if self.work.exists():
                    shutil.rmtree(self.work)
                result, calls = self._run_chain(*fixture, name)
                self.assertEqual(0, result.returncode, result.stderr)
                seeds = [20260905, 20260906] if "wide" in name else [20260905]
                builds = [cmd for cmd in calls if "app/experiments/build_tight_dataset.py" in cmd]
                self.assertEqual(seeds, [int(cmd[cmd.index("--seed") + 1]) for cmd in builds])
                expected = []
                for seed, cmd in zip(seeds, builds, strict=True):
                    key, gate_key, _, _ = self.plan(seed=seed, lines=lines)
                    self.assertEqual(self.work / ".staging", Path(cmd[cmd.index("--out") + 1]).parent)
                    receipt = self.work / key / "arms.json"
                    self.assertTrue(receipt.is_file())
                    doc = json.loads(receipt.read_text())
                    self.assertEqual(f"Alias_s{seed}", doc.get("legacy_tag"))
                    self.assertEqual(selection.get_selection_input(self.first, self.book, seed),
                                     doc.get("selection_input"))
                    expected.extend((key, gate_key, arm, lines) for arm in ("control", "tight"))
                self._assert_gate_paths(result, calls, expected)

    def test_cli_refuses_unknown_destinations_and_incomplete_stages(self):
        work = self.root / "ab_test_runtime/tight_selection"
        inputs = [self.first.name, self.book.name, hashlib.sha256(self.first.read_bytes()).hexdigest(), 42]
        identity = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        tag = f"selection_{identity}_s42"
        stage = work / ".staging" / f"{tag}.active"
        final = work / tag
        pair = {"seed": 42, "arms": {"control": {}, "tight": {}}}
        for directory in (stage, final):
            (directory / "control").mkdir(parents=True)
            (directory / "arms.json").write_text(json.dumps(pair))
        (final / "tight").mkdir()
        source = [str(self.first), str(self.book), "42"]
        publish = ["publish", str(stage), tag, *source, self.first.name]
        for args, reason in ((publish, "Invalid staged"),
                             (["plan", self.first.name, *source, "6", "pair"], "Refusing unverified"),
                             (["prepare", tag, *source, "half"], "Refusing unverified"),
                             (publish, "Refusing to overwrite")):
            with self.subTest(reason=reason, command=args[0]):
                result = subprocess.run([sys.executable, selection.__file__, *args], cwd=self.root,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(2, result.returncode, result.stderr)
                self.assertIn(reason, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(pair, json.loads((final / "arms.json").read_text()))
            if reason == "Invalid staged":
                (stage / "tight").mkdir()

    def test_publish_refuses_staged_receipt_with_mismatched_seed(self):
        key, _, _, _ = self.plan(seed=42)
        stage = self.work / ".staging" / f"{key}.wrong_seed"
        for arm in ("control", "tight"):
            (stage / arm).mkdir(parents=True)
        (stage / "arms.json").write_text(json.dumps({"seed": 43, "arms": {"control": {}, "tight": {}}}))
        with self.assertRaisesRegex(selection.SelectionPlanError, "Invalid staged"):
            selection.publish_selection_build(self.root, stage, key, self.first, self.book, 42)
        self.assertFalse((self.work / key).exists())
        self.assertTrue((stage / "arms.json").is_file())

    def test_reader_keeps_both_rows_when_training_folder_contains_nonregular_entries(self):
        _, old, key, _ = self._make_historical_pair()
        both = sorted([old.name, key])

        def tags():
            books = arm_stats.collect_books(self.work, ["control", "tight"], 1, np.random.default_rng(1))
            return sorted(row["tag"] for row in books)

        self.assertEqual([key], tags())

        # Matching subdirectories in both train directories cannot prove content equality.
        for directory in (old, self.work / key):
            (directory / "control/train/abandoned.tmp").mkdir()
        self.assertEqual(both, tags())
        for directory in (old, self.work / key):
            (directory / "control/train/abandoned.tmp").rmdir()
        self.assertEqual([key], tags())

        # Matching FIFOs with no writer must never block and must keep both rows.
        if hasattr(os, "mkfifo"):
            pipes = [directory / "control/train/abandoned.tmp" for directory in (old, self.work / key)]
            for pipe in pipes:
                os.mkfifo(pipe)
            try:
                start = time.monotonic()
                self.assertEqual(both, tags())
                self.assertLess(time.monotonic() - start, 3.0)
            finally:
                for pipe in pipes:
                    pipe.unlink()
            self.assertEqual([key], tags())

        # Matching symlinks (both dangling and pointing to a real clip) must keep both rows.
        try:
            for target_name in ("missing.wav", "train_0001.wav"):
                links = [directory / "control/train/link.tmp" for directory in (old, self.work / key)]
                for link in links:
                    os.symlink(target_name, link)
                try:
                    self.assertEqual(both, tags())
                finally:
                    for link in links:
                        link.unlink()
        except OSError:
            pass
        self.assertEqual([key], tags())

    def test_ensure_arm_adapter_locks_reuses_and_cleans_failed_training(self):
        key, gate_6, _, _ = self.plan()
        self.record(key, gate_tag=gate_6)
        adapter_dir = self.work / key / "control/adapter"
        log_path = self.root / "logs/train.log"

        # Already complete adapter is reused without running the command.
        with patch.object(selection, "_run_training_command") as run_cmd:
            self.assertEqual((False, 0, True), selection.ensure_arm_adapter(
                self.root, key, "control", log_path, [sys.executable, "-c", "pass"]))
            run_cmd.assert_not_called()

        # Missing any single required adapter file triggers training and checks all four files.
        required_files = (
            "adapter_model.safetensors",
            "adapter_config.json",
            "training_meta.json",
            "ref_sample.wav",
        )
        for required in required_files:
            saved = (adapter_dir / required).read_bytes()
            (adapter_dir / required).unlink()
            self.assertFalse(selection._has_complete_adapter(adapter_dir), required)
            (adapter_dir / required).mkdir()
            self.assertFalse(selection._has_complete_adapter(adapter_dir), f"dir:{required}")
            (adapter_dir / required).rmdir()
            (adapter_dir / required).write_bytes(saved)
        self.assertTrue(selection._has_complete_adapter(adapter_dir))

        # Validation errors (create bogus dir so only arm validation rejects it).
        bogus_dir = self.work / key / "bogus"
        bogus_dir.mkdir()
        try:
            with self.assertRaisesRegex(ValueError, "unsupported selection arm"):
                selection.ensure_arm_adapter(self.root, key, "bogus", log_path, [sys.executable])
        finally:
            bogus_dir.rmdir()
        with self.assertRaisesRegex(ValueError, "empty"):
            selection.ensure_arm_adapter(self.root, key, "control", log_path, [])
        for bad_tag in ("", ".", "..", "nested/tag"):
            with self.assertRaisesRegex(selection.SelectionPlanError, "Invalid selection tag"):
                selection.ensure_arm_adapter(self.root, bad_tag, "control", log_path, [sys.executable])
        with self.assertRaisesRegex(selection.SelectionPlanError, "Missing selection arm directory"):
            selection.ensure_arm_adapter(self.root, key, "half", log_path, [sys.executable])

        # Failed training cleans up partial/written adapter dir, overwrites old log, and returns ready=False.
        shutil.rmtree(adapter_dir)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("stale-previous-log\n", encoding="utf-8")
        fail_script = (
            "from pathlib import Path; import sys; "
            "out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); "
            "[(out / n).write_bytes(b'x') for n in ("
            "'adapter_model.safetensors','adapter_config.json','training_meta.json','ref_sample.wav')]; "
            "print('trainer failed'); sys.exit(4)"
        )
        self.assertEqual(
            (True, 4, False),
            selection.ensure_arm_adapter(self.root, key, "control", log_path,
                                         [sys.executable, "-c", fail_script, str(adapter_dir)]),
        )
        self.assertFalse(adapter_dir.exists())
        log_text = log_path.read_text(encoding="utf-8")
        self.assertIn("trainer failed", log_text)
        self.assertNotIn("stale-previous-log", log_text)

        # Direct non---output_dir caller failing on a pre-existing partial adapter preserves old files.
        adapter_dir.mkdir(parents=True)
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"old-weights")
        (adapter_dir / "candidates" / "epoch-1").mkdir(parents=True)
        (adapter_dir / "candidates" / "epoch-1" / "adapter_model.safetensors").write_bytes(b"old-cand")
        partial_new_script = (
            "from pathlib import Path; import sys; "
            "out = Path(sys.argv[1]); "
            "(out / 'new_file.tmp').write_bytes(b'new'); "
            "(out / 'new_dir').mkdir(exist_ok=True); "
            "(out / 'new_dir' / 'nested.tmp').write_bytes(b'nested'); "
            "sys.exit(4)"
        )
        self.assertEqual(
            (True, 4, False),
            selection.ensure_arm_adapter(self.root, key, "control", log_path,
                                         [sys.executable, "-c", partial_new_script, str(adapter_dir)]),
        )
        self.assertTrue((adapter_dir / "adapter_model.safetensors").is_file())
        self.assertEqual(b"old-weights", (adapter_dir / "adapter_model.safetensors").read_bytes())
        self.assertEqual(b"old-cand", (adapter_dir / "candidates/epoch-1/adapter_model.safetensors").read_bytes())
        self.assertFalse((adapter_dir / "new_file.tmp").exists())
        self.assertFalse((adapter_dir / "new_dir").exists())
        shutil.rmtree(adapter_dir)

        # Staged --output_dir preserves all pre-existing partial files byte for byte on failure/incomplete.
        adapter_dir.mkdir(parents=True)
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"old-weights")
        (adapter_dir / "adapter_config.json").write_text('{"r":64}', encoding="utf-8")
        (adapter_dir / "training_meta.json").write_text('{"k":"v"}', encoding="utf-8")
        (adapter_dir / "ref_sample.txt").write_text("ref", encoding="utf-8")
        (adapter_dir / "candidates" / "epoch-1").mkdir(parents=True)
        (adapter_dir / "candidates" / "epoch-1" / "adapter_model.safetensors").write_bytes(b"old-cand")

        def snapshot(folder):
            return {
                str(p.relative_to(folder)): p.read_bytes()
                for p in sorted(folder.rglob("*")) if p.is_file()
            }

        before_partial = snapshot(adapter_dir)
        staged_fail_script = (
            "from pathlib import Path; import sys; "
            "out = Path(sys.argv[sys.argv.index('--output_dir') + 1]); "
            "out.mkdir(parents=True, exist_ok=True); "
            "[(out / n).write_bytes(b'corrupt') for n in ("
            "'adapter_model.safetensors','adapter_config.json','training_meta.json','ref_sample.wav')]; "
            "sys.exit(4)"
        )
        self.assertEqual(
            (True, 4, False),
            selection.ensure_arm_adapter(
                self.root, key, "control", log_path,
                [sys.executable, "-c", staged_fail_script, "--output_dir", str(adapter_dir)],
            ),
        )
        self.assertEqual(before_partial, snapshot(adapter_dir))
        self.assertEqual([], list((self.work / key / "control").glob(".adapter_stage_*")))

        # Trainer exiting 4 before writing any output preserves pre-existing files byte for byte.
        self.assertEqual(
            (True, 4, False),
            selection.ensure_arm_adapter(
                self.root, key, "control", log_path,
                [sys.executable, "-c", "import sys; sys.exit(4)", "--output_dir", str(adapter_dir)],
            ),
        )
        self.assertEqual(before_partial, snapshot(adapter_dir))
        self.assertEqual([], list((self.work / key / "control").glob(".adapter_stage_*")))

        # Trainer exiting 0 with incomplete staged output preserves pre-existing files and returns ready=False.
        staged_incomplete_script = (
            "from pathlib import Path; import sys; "
            "out = Path(sys.argv[sys.argv.index('--output_dir') + 1]); "
            "(out / 'adapter_model.safetensors').write_bytes(b'only-one')"
        )
        self.assertEqual(
            (True, 0, False),
            selection.ensure_arm_adapter(
                self.root, key, "control", log_path,
                [sys.executable, "-c", staged_incomplete_script, "--output_dir", str(adapter_dir)],
            ),
        )
        self.assertEqual(before_partial, snapshot(adapter_dir))
        self.assertEqual([], list((self.work / key / "control").glob(".adapter_stage_*")))

        # Complete staged run with --output_dir=<path> replaces partial adapter atomically.
        staged_ok_eq_script = (
            "from pathlib import Path; import sys; "
            "val = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--output_dir=')][0]; "
            "out = Path(val); "
            "[(out / n).write_bytes(b'fresh') for n in ("
            "'adapter_model.safetensors','adapter_config.json','training_meta.json','ref_sample.wav')]"
        )
        self.assertEqual(
            (True, 0, True),
            selection.ensure_arm_adapter(
                self.root, key, "control", log_path,
                [sys.executable, "-c", staged_ok_eq_script, f"--output_dir={adapter_dir}"],
            ),
        )
        self.assertEqual(b"fresh", (adapter_dir / "adapter_model.safetensors").read_bytes())
        self.assertFalse((adapter_dir / "candidates").exists())
        self.assertEqual([], list((self.work / key / "control").glob(".adapter_stage_*")))
        self.assertEqual([], list((self.work / key / "control").glob(".adapter_backup_*")))
        shutil.rmtree(adapter_dir)

        # Invalid/mismatched --output_dir flags fail loudly without launching the trainer.
        for bad_args in (
            [sys.executable, "--output_dir"],
            [sys.executable, "--output_dir", str(adapter_dir), "--output_dir", str(adapter_dir)],
            [sys.executable, "--output_dir", str(self.root / "elsewhere")],
        ):
            with self.assertRaises(selection.SelectionPlanError):
                selection.ensure_arm_adapter(self.root, key, "control", log_path, bad_args)

        # _publish_staged_adapter restores backup if second rename fails.
        adapter_dir.mkdir(parents=True)
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"keep-old")
        stage_tmp = self.work / key / "control" / ".adapter_stage_rollback"
        stage_tmp.mkdir()
        (stage_tmp / "adapter_model.safetensors").write_bytes(b"new-val")
        real_rename = os.rename
        rename_calls = []

        def fail_second_rename(src, dst):
            rename_calls.append((src, dst))
            if len(rename_calls) == 2:
                raise OSError("rename boom")
            return real_rename(src, dst)

        with patch.object(os, "rename", side_effect=fail_second_rename):
            with self.assertRaisesRegex(OSError, "rename boom"):
                selection._publish_staged_adapter(stage_tmp, adapter_dir)
        self.assertTrue((adapter_dir / "adapter_model.safetensors").is_file())
        self.assertEqual(b"keep-old", (adapter_dir / "adapter_model.safetensors").read_bytes())
        self.assertEqual([], list((self.work / key / "control").glob(".adapter_backup_*")))

        # Rollback when target did not exist beforehand (backup_dir is None) raises cleanly.
        shutil.rmtree(adapter_dir)
        with patch.object(os, "rename", side_effect=OSError("rename boom")):
            with self.assertRaisesRegex(OSError, "rename boom"):
                selection._publish_staged_adapter(stage_tmp, adapter_dir)
        self.assertFalse(adapter_dir.exists())

        # Rollback refuses to clobber a directory that appeared at adapter_dir during the failed rename.
        adapter_dir.mkdir()
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"keep-old")
        rename_calls.clear()

        def appear_and_fail(src, dst):
            rename_calls.append((src, dst))
            if len(rename_calls) == 2:
                adapter_dir.mkdir()
                (adapter_dir / "winner.txt").write_bytes(b"winner")
                raise OSError("rename race")
            return real_rename(src, dst)

        with patch.object(os, "rename", side_effect=appear_and_fail):
            with self.assertRaisesRegex(OSError, "rename race"):
                selection._publish_staged_adapter(stage_tmp, adapter_dir)
        self.assertEqual(b"winner", (adapter_dir / "winner.txt").read_bytes())
        for leftover in (self.work / key / "control").glob(".adapter_backup_*"):
            shutil.rmtree(leftover)
        shutil.rmtree(stage_tmp)
        shutil.rmtree(adapter_dir)

        # Failed training must not call rmtree on a symlinked adapter path.
        external_dir = self.root / "external_adapter"
        external_dir.mkdir()
        (external_dir / "keep.txt").write_text("keep")
        try:
            os.symlink(external_dir, adapter_dir)
        except OSError:
            pass
        else:
            try:
                res = selection.ensure_arm_adapter(
                    self.root, key, "control", log_path,
                    [sys.executable, "-c", "import sys; sys.exit(4)"],
                )
                self.assertIsNone(selection._snapshot_adapter_entries(adapter_dir))
                selection._cleanup_new_adapter_entries(adapter_dir, None)
                self.assertTrue((external_dir / "keep.txt").is_file())
                with self.assertRaisesRegex(selection.SelectionPlanError, "symlinked"):
                    selection.ensure_arm_adapter(
                        self.root, key, "control", log_path,
                        [sys.executable, "-c", "import sys; sys.exit(4)", "--output_dir", str(adapter_dir)],
                    )
            except OSError as exc:
                self.fail(f"Failed training followed adapter symlink: {exc}")
            finally:
                if adapter_dir.is_symlink():
                    adapter_dir.unlink()
            self.assertEqual((True, 4, False), res)
            self.assertTrue((external_dir / "keep.txt").is_file())

        # Non-directory adapter target with --output_dir is refused cleanly.
        adapter_dir.write_text("not-a-dir", encoding="utf-8")
        try:
            with self.assertRaisesRegex(selection.SelectionPlanError, "non-directory"):
                selection.ensure_arm_adapter(
                    self.root, key, "control", log_path,
                    [sys.executable, "-c", "pass", "--output_dir", str(adapter_dir)],
                )
        finally:
            adapter_dir.unlink()

        # Zero exit without all four files returns ready=False.
        partial_script = (
            "from pathlib import Path; import sys; "
            "out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); "
            "(out / 'adapter_model.safetensors').write_bytes(b'only-one')"
        )
        self.assertEqual(
            (True, 0, False),
            selection.ensure_arm_adapter(self.root, key, "control", log_path,
                                         [sys.executable, "-c", partial_script, str(adapter_dir)]),
        )
        shutil.rmtree(adapter_dir)

        # Concurrent waiter blocks on the per-arm lock, then reuses the winner's adapter.
        started = threading.Event()
        release = threading.Event()
        invocations = []

        def fake_train(command, log_handle, lock_fd=None):
            if os.name == "nt":
                self.assertIsNone(lock_fd)
            else:
                self.assertIsInstance(lock_fd, int)
            invocations.append(command[0])
            started.set()
            release.wait(timeout=5)
            adapter_dir.mkdir(parents=True, exist_ok=True)
            for name in selection._ADAPTER_FILES:
                (adapter_dir / name).write_bytes(command[0].encode())
            return 0

        results = {}
        with patch.object(selection, "_run_training_command", side_effect=fake_train):
            t1 = threading.Thread(
                target=lambda: results.__setitem__("first", selection.ensure_arm_adapter(
                    self.root, key, "control", log_path, ["first-campaign"])))
            t2 = threading.Thread(
                target=lambda: results.__setitem__("second", selection.ensure_arm_adapter(
                    self.root, key, "control", log_path, ["second-campaign"])))
            t1.start()
            self.assertTrue(started.wait(timeout=5))
            t2.start()
            time.sleep(0.15)
            self.assertTrue(t2.is_alive())
            self.assertEqual(["first-campaign"], invocations)
            release.set()
            t1.join(timeout=5)
            t2.join(timeout=5)

        self.assertEqual((True, 0, True), results["first"])
        self.assertEqual((False, 0, True), results["second"])
        self.assertEqual(["first-campaign"], invocations)
        self.assertEqual(b"first-campaign", (adapter_dir / "adapter_model.safetensors").read_bytes())
        self.assertTrue((self.work / key / ".train_control.lock").is_file())

        # Windows shebang dispatch in _run_training_command.
        shebang = self.root / "fake_py"
        shebang.write_bytes(b"#!/bin/sh\nexit 0\n")
        binary = self.root / "fake_bin"
        binary.write_bytes(b"\x7fELF")
        with open(log_path, "wb") as handle:
            with patch.object(os, "name", "posix"), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as mrun:
                self.assertEqual(0, selection._run_training_command([str(shebang), "arg"], handle, lock_fd=7))
                self.assertEqual([str(shebang), "arg"], mrun.call_args.args[0])
                self.assertEqual((7,), mrun.call_args.kwargs.get("pass_fds"))
            with patch.object(os, "name", "nt"), \
                    patch.object(shutil, "which", return_value="/bin/sh"), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as mrun:
                self.assertEqual(0, selection._run_training_command([str(shebang), "arg"], handle, lock_fd=7))
                self.assertEqual(["/bin/sh", str(shebang), "arg"], mrun.call_args.args[0])
                self.assertNotIn("pass_fds", mrun.call_args.kwargs)
            with patch.object(os, "name", "nt"), \
                    patch.object(shutil, "which", return_value=None), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as mrun:
                self.assertEqual(0, selection._run_training_command([str(shebang)], handle))
                self.assertEqual(["sh", str(shebang)], mrun.call_args.args[0])
            with patch.object(os, "name", "nt"), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as mrun:
                self.assertEqual(0, selection._run_training_command([str(binary)], handle))
                self.assertEqual([str(binary)], mrun.call_args.args[0])
            with patch.object(os, "name", "nt"), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as mrun:
                self.assertEqual(0, selection._run_training_command([str(self.root / "absent_cmd")], handle))
                self.assertEqual([str(self.root / "absent_cmd")], mrun.call_args.args[0])

    def test_cli_train_and_runners_handle_failures_and_concurrent_campaigns(self):
        fixture = self._setup_chain_fixture()
        repo, runtime, interpreter = fixture
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name}]}))

        # CLI train contract checks.
        bad_train = subprocess.run(
            [sys.executable, selection.__file__, "train", "tag", "control", "log"],
            cwd=self.root, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(1, bad_train.returncode)
        self.assertIn("train requires", bad_train.stderr)

        bad_sep = subprocess.run(
            [sys.executable, selection.__file__, "train", "tag", "control", "log", "nope", "cmd"],
            cwd=self.root, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(1, bad_sep.returncode)

        missing_arm = subprocess.run(
            [sys.executable, selection.__file__, "train", "missing", "control",
             str(self.root / "t.log"), "--", sys.executable, "-c", "pass"],
            cwd=self.root, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(2, missing_arm.returncode)
        self.assertIn("Missing selection arm directory", missing_arm.stderr)

        # CLI train reuses an existing adapter quietly (exit 0, no TRAIN output) and exits 3 on failure.
        self.record(self.legacy)
        reused_cli = subprocess.run(
            [sys.executable, selection.__file__, "train", self.legacy, "control",
             str(self.root / "reuse.log"), "--", sys.executable, "-c", "import sys; sys.exit(9)"],
            cwd=self.root, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(0, reused_cli.returncode, reused_cli.stderr)
        self.assertEqual("", reused_cli.stdout)

        shutil.rmtree(self.work / self.legacy / "control/adapter")
        failed_cli = subprocess.run(
            [sys.executable, selection.__file__, "train", self.legacy, "control",
             str(self.root / "fail.log"), "--", sys.executable, "-c", "import sys; sys.exit(4)"],
            cwd=self.root, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(3, failed_cli.returncode, failed_cli.stderr)
        self.assertIn(f"TRAIN {self.legacy}/control rc=4", failed_cli.stdout)
        self.assertIn("  no adapter", failed_cli.stdout)
        self.assertEqual("", failed_cli.stderr)

        # All five runners report failed/incomplete training, skip gating, and stop on unexpected exit.
        for name in ("tight_selection_finish_seed1_20260905", "tight_selection_wide_20260905",
                     "tight_selection_wide_20260905b", "half_arm_20260905", "middle_arm_20260905"):
            is_ext = not name.startswith("tight_selection")
            for mode in ("fail", "incomplete", "rc2", "rc7"):
                with self.subTest(chain=name, mode=mode):
                    if self.work.exists():
                        shutil.rmtree(self.work)
                    for p in self.gates.glob("*.json"):
                        p.unlink()
                    if is_ext:
                        self.record(self.legacy)
                    extra = {"FAIL_TRAIN": "1"} if mode == "fail" else (
                        {"INCOMPLETE_TRAIN": "1"} if mode == "incomplete" else (
                            {"FAILED_COMMAND": "train", "COMMAND_RC": "2" if mode == "rc2" else "7"}))
                    result, calls = self._run_chain(repo, runtime, interpreter, name, extra)
                    self.assertEqual(7 if mode == "rc7" else 1, result.returncode)
                    self.assertNotIn("ALL DONE", result.stdout)
                    self.assertFalse(any("verify_adapter_identity.py" in " ".join(c) for c in calls))
                    if mode in ("fail", "incomplete"):
                        self.assertIn("TRAIN ", result.stdout)
                        self.assertIn("  no adapter", result.stdout)
                        self.assertIn("FAILED ROWS:", result.stderr)
                    elif mode == "rc2":
                        self.assertIn("FAILED ROWS:", result.stderr)

    def test_concurrent_wide_and_finish_share_one_training_and_six_valid_gates(self):
        from tests.test_support import copy_bash_fixture, get_bash_executable, get_bash_path

        repo, runtime, interpreter = self._setup_chain_fixture()
        (runtime / "tight_selection_books.json").write_text(json.dumps({
            "books": [{"dataset": self.first.name, "book": self.book.name}]}))
        for name in ("tight_selection_wide_20260905", "tight_selection_finish_seed1_20260905"):
            script = runtime / (name + ".sh")
            copy_bash_fixture(repo / "ab_test_runtime" / script.name, script)
            script.write_text(script.read_text().replace('"/tmp/', '"$R/'), newline="\n")
        (self.root / "calls").write_text("")
        base_env = {**os.environ, "PLANNER": selection.__file__, "REAL_GATE": "1",
                    "ALEXANDRIA_ZIPS_DIR": get_bash_path(self.root),
                    "ALEXANDRIA_SIBLING_PYTHON": get_bash_path(interpreter)}
        bash = get_bash_executable()

        def launch(name, campaign):
            return subprocess.Popen(
                [bash, str(runtime / (name + ".sh"))], cwd=self.root,
                env={**base_env, "RACE_CAMPAIGN": campaign},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

        def wait_file(flag, proc):
            deadline = time.monotonic() + 15
            while not (self.root / flag).is_file() and time.monotonic() < deadline:
                if proc.poll() is not None:
                    self.fail(f"runner exited early before {flag}: rc={proc.returncode}")
                time.sleep(0.02)
            self.assertTrue((self.root / flag).is_file(), flag)

        wide = launch("tight_selection_wide_20260905", "wide")
        finish = None
        try:
            wait_file("wide-staged", wide)
            finish = launch("tight_selection_finish_seed1_20260905", "finish")
            wait_file("finish-training", finish)
            (self.root / "wide-release").touch()
            time.sleep(0.35)
            # Wide must still be waiting on the control training lock rather than overwriting.
            self.assertIsNone(wide.poll())
            (self.root / "finish-release").touch()
            w_out, w_err = wide.communicate(timeout=30)
            f_out, f_err = finish.communicate(timeout=30)
        finally:
            (self.root / "wide-release").touch()
            (self.root / "finish-release").touch()
            for proc in (wide, finish):
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)

        self.assertEqual(0, wide.returncode, w_err + w_out)
        self.assertEqual(0, finish.returncode, f_err + f_out)
        calls = [json.loads(line) for line in (self.root / "calls").read_text().splitlines() if line]
        train_outputs = [Path(cmd[cmd.index("--output_dir") + 1])
                         for cmd in calls if "app/train_lora.py" in cmd]
        s1_control_trains = [
            p for p in train_outputs
            if p.name == "adapter"
            and p.parent.name.startswith(".adapter_stage_")
            and p.parent.parent.as_posix().endswith("_s20260905/control")
        ]
        self.assertEqual(1, len(s1_control_trains), train_outputs)
        self.assertEqual([], list(self.work.rglob(".adapter_stage_*")))
        self.assertEqual([], list(self.work.rglob(".adapter_backup_*")))
        gate_files = sorted(self.gates.glob("tight_gate__*.json"))
        self.assertEqual(6, len(gate_files))
        for gate_file in gate_files:
            doc = json.loads(gate_file.read_text())
            adapter = Path(gate.REPO, doc["adapter"]).resolve()
            self.assertTrue(adapter.is_dir(), adapter)
            checked = gate.get_completed_identity_gate(gate_file, adapter, adapter.parent, doc["lines"])
            self.assertEqual(doc["median_ecapa"], checked["median_ecapa"])

    def test_orphaned_trainer_retains_arm_lock_after_wrapper_sigkill(self):
        import signal

        if not (hasattr(signal, "SIGSTOP") and hasattr(signal, "SIGKILL") and os.name != "nt"):
            return
        runtime = self.root / "ab_test_runtime"
        runtime.mkdir(exist_ok=True)
        self.work = runtime / "tight_selection"
        self.gates = runtime / "experiments"
        self.gates.mkdir(exist_ok=True)
        key, gate_6, _, _ = self.plan()
        self.record(key, gate_tag=gate_6)
        adapter_dir = self.work / key / "control/adapter"
        shutil.rmtree(adapter_dir)
        marker = self.root / "trainer_pid.json"
        release = self.root / "trainer_release"
        log_1 = self.root / "wrap1.log"
        log_2 = self.root / "wrap2.log"
        trainer_code = (
            "import json, os, sys, time\n"
            "from pathlib import Path\n"
            "out = Path(sys.argv[sys.argv.index('--output_dir') + 1])\n"
            "marker = Path(sys.argv[1])\n"
            "release = Path(sys.argv[2])\n"
            "marker.write_text(json.dumps({'pid': os.getpid(), 'ppid': os.getppid()}))\n"
            "deadline = time.monotonic() + 20\n"
            "while not release.exists():\n"
            "    if time.monotonic() > deadline:\n"
            "        sys.exit(74)\n"
            "    time.sleep(0.02)\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "for n in ('adapter_model.safetensors', 'adapter_config.json', 'training_meta.json', 'ref_sample.wav'):\n"
            "    (out / n).write_bytes(b'ok')\n"
        )
        wrap1 = subprocess.Popen(
            [sys.executable, selection.__file__, "train", key, "control", str(log_1), "--",
             sys.executable, "-c", trainer_code, str(marker), str(release), "--output_dir", str(adapter_dir)],
            cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        wrap2 = None
        trainer_pid = None
        try:
            deadline = time.monotonic() + 10
            while (not marker.exists() or not marker.stat().st_size) and time.monotonic() < deadline:
                if wrap1.poll() is not None:
                    self.fail(f"first wrapper exited early: rc={wrap1.returncode}")
                time.sleep(0.02)
            info = json.loads(marker.read_text(encoding="utf-8"))
            trainer_pid = info["pid"]
            self.assertEqual(wrap1.pid, info["ppid"])

            # Pause trainer, then SIGKILL only the Python lock wrapper.
            os.kill(trainer_pid, signal.SIGSTOP)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                state = Path(f"/proc/{trainer_pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                if state == "T":
                    break
                time.sleep(0.02)
            os.kill(wrap1.pid, signal.SIGKILL)
            wrap1.wait(timeout=5)

            # Second wrapper must stay blocked while the paused orphan still holds the inherited flock fd.
            wrap2 = subprocess.Popen(
                [sys.executable, selection.__file__, "train", key, "control", str(log_2), "--",
                 sys.executable, "-c", trainer_code, str(self.root / "marker2.json"), str(release),
                 "--output_dir", str(adapter_dir)],
                cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            time.sleep(0.35)
            self.assertIsNone(wrap2.poll())
            self.assertFalse((self.root / "marker2.json").exists())

            release.touch()
            os.kill(trainer_pid, signal.SIGCONT)
            out2, err2 = wrap2.communicate(timeout=15)
            self.assertEqual(0, wrap2.returncode, err2 + out2)
            self.assertTrue(selection._has_complete_adapter(adapter_dir))
            self.assertTrue((self.root / "marker2.json").exists())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    state = Path(f"/proc/{trainer_pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                except FileNotFoundError:
                    break
                if state == "Z":
                    break
                time.sleep(0.02)
            trainer_pid = None
        finally:
            release.touch()
            if trainer_pid is not None:
                try:
                    os.kill(trainer_pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            for proc in (wrap1, wrap2):
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)

    def test_staged_training_isolates_checkpoint_journals_and_recovers_all_crash_phases(self):
        import io
        import wave

        app_dir = Path(__file__).resolve().parents[1]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wf.writeframes((200).to_bytes(2, "little") * 4096)
        wav_bytes = buf.getvalue()

        trainer = self.root / "real_ckpt_trainer.py"
        trainer.write_text(
            "import argparse, os, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(app_dir)!r})\n"
            "import adapter_checkpoint_transaction as act\n"
            "from lora_evidence import get_file_sha256\n"
            "from voice_manifest import validate_adapter_training_output\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output_dir', required=True)\n"
            "parser.add_argument('--record_out', required=True)\n"
            "args = parser.parse_args()\n"
            "out = Path(args.output_dir)\n"
            "Path(args.record_out).write_text(str(out), encoding='utf-8')\n"
            "validate_adapter_training_output(str(out))\n"
            "def writer(staging):\n"
            "    p = Path(staging)\n"
            "    (p / 'adapter_model.safetensors').write_bytes(b'real-ckpt-weights')\n"
            "    (p / 'adapter_config.json').write_text('{\"r\":64}', encoding='utf-8')\n"
            f"    (p / 'ref_sample.wav').write_bytes({wav_bytes!r})\n"
            "    w_sha = get_file_sha256(str(p / 'adapter_model.safetensors'))\n"
            "    r_sha = get_file_sha256(str(p / 'ref_sample.wav'))\n"
            "    meta = '{\"ref_sample_text\":\"hello\",\"checkpoint_sha256\":\"' + w_sha + '\",\"reference_audio_sha256\":\"' + r_sha + '\"}'\n"
            "    (p / 'training_meta.json').write_text(meta, encoding='utf-8')\n"
            "crash = os.environ.get('CRASH_PHASE', '')\n"
            "if crash == 'publishing_before_move':\n"
            "    act._move = lambda src, dst: os._exit(137)\n"
            "elif crash == 'publishing_after_move':\n"
            "    orig_save = act._save_journal\n"
            "    def crash_save(adapter, data):\n"
            "        if data.get('phase') == 'committed':\n"
            "            os._exit(137)\n"
            "        return orig_save(adapter, data)\n"
            "    act._save_journal = crash_save\n"
            "elif crash == 'committed_before_finish':\n"
            "    act._finish = lambda adapter, workspace: os._exit(137)\n"
            "act.validate_adapter_checkpoint_generation = lambda d: {}\n"
            "act.save_adapter_checkpoint(str(out), writer)\n",
            encoding="utf-8",
        )

        tag = "selection_ckpt_crash_s20260905"
        arm_dir = self.work / tag / "control"
        arm_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir = arm_dir / "adapter"
        log_path = self.root / "logs/ckpt_crash.log"
        record_out = self.root / "recorded_stage_out.txt"

        for phase in ("publishing_before_move", "publishing_after_move", "committed_before_finish"):
            with self.subTest(phase=phase):
                if adapter_dir.exists():
                    shutil.rmtree(adapter_dir)
                cmd = [
                    sys.executable, str(trainer),
                    "--output_dir", str(adapter_dir),
                    "--record_out", str(record_out),
                ]
                with patch.dict(os.environ, {"CRASH_PHASE": phase}):
                    crashed = selection.ensure_arm_adapter(self.root, tag, "control", log_path, cmd)
                self.assertEqual((True, 137, False), crashed)
                staged_path = Path(record_out.read_text(encoding="utf-8"))
                self.assertEqual("adapter", staged_path.name)
                self.assertTrue(staged_path.parent.name.startswith(".adapter_stage_"))
                self.assertEqual(arm_dir.resolve(), staged_path.parent.parent.resolve())
                self.assertEqual([], sorted(p.name for p in arm_dir.iterdir()))
                self.assertEqual([], list(arm_dir.glob(".checkpoint_generation-*")))
                self.assertEqual([], list(arm_dir.glob(".checkpoint-generation-*")))
                self.assertEqual([], list(arm_dir.glob(".adapter_stage_*")))

                with patch.dict(os.environ, {"CRASH_PHASE": ""}):
                    retried = selection.ensure_arm_adapter(self.root, tag, "control", log_path, cmd)
                self.assertEqual((True, 0, True), retried)
                self.assertEqual(["adapter"], sorted(p.name for p in arm_dir.iterdir()))
                self.assertEqual(b"real-ckpt-weights", (adapter_dir / "adapter_model.safetensors").read_bytes())

        # Stray .adapter_stage_* (with leftover checkpoint journal) and mid-swap .adapter_backup_*
        # from a SIGKILLed prior wrapper must not block retry or lose the backup.
        shutil.rmtree(adapter_dir)
        stale_stage = arm_dir / ".adapter_stage_killed123"
        (stale_stage / "adapter").mkdir(parents=True)
        (stale_stage / "adapter" / "adapter_model.safetensors").write_bytes(b"stale")
        (stale_stage / ".checkpoint_generation-000000000000000000000000.json").write_text('{"corrupt":true}')
        (stale_stage / ".checkpoint-generation-00000000000000000000000000000000").mkdir()
        midswap_backup = arm_dir / ".adapter_backup_killed456"
        midswap_backup.mkdir()
        (midswap_backup / "adapter_model.safetensors").write_bytes(b"old-partial")
        try:
            with patch.dict(os.environ, {"CRASH_PHASE": ""}):
                recovered = selection.ensure_arm_adapter(
                    self.root, tag, "control", log_path,
                    [sys.executable, str(trainer), "--output_dir", str(adapter_dir), "--record_out", str(record_out)],
                )
            self.assertEqual((True, 0, True), recovered)
            self.assertEqual(b"real-ckpt-weights", (adapter_dir / "adapter_model.safetensors").read_bytes())
            self.assertEqual(b"old-partial", (midswap_backup / "adapter_model.safetensors").read_bytes())
            self.assertEqual([".adapter_stage_killed123"], sorted(p.name for p in arm_dir.glob(".adapter_stage_*")))
            self.assertEqual([], list(arm_dir.glob(".checkpoint_generation-*")))
        finally:
            shutil.rmtree(stale_stage, ignore_errors=True)
            shutil.rmtree(midswap_backup, ignore_errors=True)

        # If a failing trainer removes its own stage_root before exiting, finally cleanup still succeeds.
        shutil.rmtree(adapter_dir)
        self_delete_script = (
            "import shutil, sys; from pathlib import Path; "
            "out = Path(sys.argv[sys.argv.index('--output_dir') + 1]); "
            "shutil.rmtree(out.parent); sys.exit(4)"
        )
        self.assertEqual(
            (True, 4, False),
            selection.ensure_arm_adapter(
                self.root, tag, "control", log_path,
                [sys.executable, "-c", self_delete_script, "--output_dir", str(adapter_dir)],
            ),
        )
        self.assertEqual([], list(arm_dir.glob(".adapter_stage_*")))
