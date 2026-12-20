"""Synthetic selection collisions with real build receipts and identity hashes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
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
        self.assertFalse(stale.exists())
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
            with self.assertRaisesRegex(selection.SelectionPlanError, "Failed to publish"):
                selection.publish_selection_build(self.root, dup_stage, key, self.first, self.book, 42)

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
            selection._read_build(path, 1)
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
    if os.environ.get('FAIL_PUBLISH') == '1' and len(sys.argv) > 2 and sys.argv[2] == 'publish':
        sys.stderr.write('simulated publish stop\\n')
        sys.exit(2)
    if os.environ.get('CRASH_PLAN') == '1' and len(sys.argv) > 2 and sys.argv[2] == 'plan':
        sys.exit(7)
    sys.path.insert(0, os.path.dirname(os.environ['PLANNER']))
    sys.argv = sys.argv[1:]
    runpy.run_path(os.environ['PLANNER'], run_name='__main__')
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
    out.mkdir(parents=True, exist_ok=True)
    (out / 'adapter_model.safetensors').write_bytes(b'adapter')
    (out / 'adapter_config.json').write_text('{}')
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
                outputs = [Path(cmd[-1]).name for cmd in commands if "app/experiments/verify_adapter_identity.py" in cmd]
                expected = [f"tight_gate__{gate_5}__control.json", f"tight_gate__{gate_5}__tight.json"]
                if "wide" in name:
                    build_6, gate_6, _, _ = self.plan(seed=20260906, lines=lines)
                    expected.extend([f"tight_gate__{gate_6}__control.json", f"tight_gate__{gate_6}__tight.json"])
                    receipt = self.work / build_6 / "arms.json"
                    self.assertTrue(receipt.exists())
                    self.assertEqual(selection.get_selection_input(self.first, self.book, 20260906),
                                     json.loads(receipt.read_text()).get("selection_input"))
                self.assertEqual(expected, outputs)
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
                outputs = [Path(cmd[-1]).name for cmd in commands if "app/experiments/verify_adapter_identity.py" in cmd]
                self.assertEqual([f"tight_gate__{gate_5_6}__{ext}.json"], outputs)
                self.assertFalse(any("build_" in " ".join(cmd) for cmd in commands))
                self.write_gate(build_5, gate_5_6, ext, 6)
            with self.subTest(chain=name, case="pair_stale_extension_valid"):
                (self.gates / f"tight_gate__{gate_5_6}__control.json").write_text("stale")
                result, commands = self._run_chain(repo, runtime, interpreter, name)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual([], commands)
                self.write_gate(build_5, gate_5_6, "control", 6)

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
            result, commands = self._run_chain(repo, runtime, interpreter, name)
            self.assertEqual(0, result.returncode, result.stderr)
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
