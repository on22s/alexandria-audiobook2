import hashlib
import os
import sys
import tempfile
import os
import unittest
import json
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import promote_adapters
from tests.test_support import write_test_adapter, skip_unless_symlink, assert_directory_payload_names


class FinitePromotionScoreTests(unittest.TestCase):
    INVALID = (float("nan"), float("inf"), float("-inf"),
               True, False, "0.8", [], {}, 10 ** 400)

    def _check(self, score, baseline, unseen=False):
        with tempfile.TemporaryDirectory() as root:
            gates = Path(root, "gates")
            gates.mkdir()
            models = Path(root, "models")
            (models / "voice").mkdir(parents=True)
            write_test_adapter(models)
            prefix = (promote_adapters.UNSEEN_PREFIX if unseen
                      else promote_adapters.GATE_CAMPAIGNS["promote"])
            suffix = "__clean" if unseen else ""
            (gates / f"{prefix}voice{suffix}.json").write_text(json.dumps({
                "median_ecapa": score, "passed": True,
                "generation_failures": 0,
            }))
            if unseen:
                (gates / f"{prefix}voice__shipped.json").write_text(
                    json.dumps({"median_ecapa": baseline}))
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "GATE_PREFIX", prefix), \
                 patch.object(promote_adapters, "get_adapter_source",
                              return_value=str(models)):
                return promote_adapters.check("voice", {"voice": baseline})

    def test_invalid_gate_scores_are_refused_without_exceptions(self):
        for score in self.INVALID:
            for unseen in (False, True):
                with self.subTest(score=score, unseen=unseen):
                    ok, returned_score, reason = self._check(score, 0.4, unseen)
                    self.assertFalse(ok)
                    self.assertIsNone(returned_score)
                    self.assertIn("finite", reason)

    def test_invalid_baselines_are_refused_without_exceptions(self):
        for score in self.INVALID:
            for unseen in (False, True):
                with self.subTest(score=score, unseen=unseen):
                    ok, returned_score, reason = self._check(0.8, score, unseen)
                    self.assertFalse(ok)
                    self.assertEqual(0.8, returned_score)
                    self.assertIn("finite", reason)

    def test_finite_scores_keep_threshold_and_improvement_guards(self):
        for score, baseline, expected in ((0.8, 0.4, True), (1, 0, True),
                                          (0.4, 0, False), (0.8, 0.8, False),
                                          (0.8, 0.9, False)):
            for unseen in (False, True):
                with self.subTest(score=score, baseline=baseline, unseen=unseen):
                    self.assertEqual(expected, self._check(score, baseline, unseen)[0])

    def test_nonfinite_gate_cannot_change_installed_files_or_write_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            models = root / "models"
            shipped = models / "voice"
            shipped.mkdir(parents=True)
            (shipped / "adapter_model.safetensors").write_bytes(b"shipped weights")
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([{"id": "voice", "gate_ecapa": 0.4}]))
            before = manifest.read_bytes()
            source = root / "source"
            source.mkdir()
            (source / "adapter_model.safetensors").write_bytes(b"candidate weights")
            gates = root / "gates"
            gates.mkdir()
            (gates / "gate_promote__voice.json").write_text(json.dumps({
                "median_ecapa": float("nan"), "passed": True,
                "adapter": str(source),
            }))
            backups = root / "backups"
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "shipped_scores", return_value={"voice": 0.4}), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(source)):
                self.assertEqual(1, promote_adapters.promote(["voice"], "invalid", False))
            self.assertEqual(b"shipped weights", (shipped / "adapter_model.safetensors").read_bytes())
            self.assertEqual(before, manifest.read_bytes())
            self.assertFalse(backups.exists())


class AdapterSourceTests(unittest.TestCase):
    def test_gate_path_wins_over_same_named_legacy_source(self):
        with tempfile.TemporaryDirectory() as root:
            legacy_root = Path(root, "legacy")
            decontam_root = Path(root, "decontaminate")
            Path(legacy_root, "voice", "adapter").mkdir(parents=True)
            gated = Path(decontam_root, "batch1", "voice", "adapter")
            gated.mkdir(parents=True)
            gates = Path(root, "gates")
            gates.mkdir()
            Path(gates, "gate_promote__voice.json").write_text(json.dumps({
                "adapter": str(gated), "median_ecapa": 0.7
            }), encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "SOURCE", str(legacy_root)), \
                 patch.object(promote_adapters, "DECONTAMINATE_SOURCE",
                              str(decontam_root)):
                self.assertEqual(str(gated),
                                 promote_adapters.get_adapter_source("voice"))

    def test_resolves_one_decontamination_batch(self):
        with tempfile.TemporaryDirectory() as root:
            adapter = Path(root, "batch4", "voice", "adapter")
            adapter.mkdir(parents=True)
            with patch.object(promote_adapters, "SOURCE", os.path.join(root, "legacy")), \
                 patch.object(promote_adapters, "DECONTAMINATE_SOURCE", root):
                self.assertEqual(str(adapter),
                                 promote_adapters.get_adapter_source("voice"))

    def test_refuses_ambiguous_decontamination_sources(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "batch1", "voice", "adapter").mkdir(parents=True)
            Path(root, "batch2", "voice", "adapter").mkdir(parents=True)
            with patch.object(promote_adapters, "SOURCE", os.path.join(root, "legacy")), \
                 patch.object(promote_adapters, "DECONTAMINATE_SOURCE", root):
                self.assertIsNone(promote_adapters.get_adapter_source("voice"))

    def test_installed_gate_score_overrides_stale_baseline(self):
        with tempfile.TemporaryDirectory() as root:
            gates = Path(root, "gates")
            models = Path(root, "models")
            gates.mkdir()
            models.mkdir()
            Path(gates, "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}),
                encoding="utf-8")
            Path(models, "manifest.json").write_text(json.dumps([
                {"id": "voice", "gate_ecapa": 0.7}
            ]), encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)):
                self.assertEqual(0.7, promote_adapters.shipped_scores()["voice"])

    def test_manifest_maps_training_num_samples_to_sample_count(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root, "models")
            source = Path(root, "source")
            models.mkdir()
            source.mkdir()
            Path(models, "manifest.json").write_text(
                json.dumps([{"id": "voice", "sample_count": 200}]),
                encoding="utf-8")
            Path(source, "training_meta.json").write_text(
                json.dumps({"num_samples": 180}), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_source",
                              return_value=str(source)):
                promote_adapters.update_manifest({"voice": 0.7}, "stamp")
            manifest = json.loads(Path(models, "manifest.json").read_text())
            self.assertEqual(180, manifest[0]["sample_count"])


class GateVerdictTests(unittest.TestCase):
    """The promoter must obey the gate, not re-decide what the gate decided.

    `check` re-derived pass/fail from its own MIN_ECAPA and never read
    `passed`, while the gate computes `passed` against its own --min-ecapa.
    A gate run at a stricter threshold therefore reported FAIL and was
    promoted anyway - the exact opposite of what the module docstring
    promises. Every gate on disk happens to have used the default 0.45, so
    this never fired; that is what made it worth pinning.
    """

    def _gate(self, root, **fields):
        gates = Path(root, "gates")
        gates.mkdir(exist_ok=True)
        Path(gates, "gate_promote__voice.json").write_text(
            json.dumps(fields), encoding="utf-8")
        models = Path(root, "models", "voice")
        models.mkdir(parents=True, exist_ok=True)
        write_test_adapter(Path(root, "models"))
        return gates, Path(root, "models")

    def test_a_failing_gate_is_refused_even_when_it_clears_min_ecapa(self):
        with tempfile.TemporaryDirectory() as root:
            gates, models = self._gate(
                root, median_ecapa=0.50, threshold=0.65, passed=False)
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_source",
                              return_value=str(models)):
                ok, score, reason = promote_adapters.check("voice", {"voice": 0.40})
            # 0.50 clears MIN_ECAPA (0.45) and beats the shipped 0.40, so the
            # old threshold-only logic accepted it.
            self.assertGreater(score, promote_adapters.MIN_ECAPA)
            self.assertFalse(ok, "a gate that says FAIL must not be promoted")
            self.assertIn("FAIL", reason)

    def test_an_unfinished_identity_check_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            gates, models = self._gate(
                root, median_ecapa=0.70, threshold=0.45, passed=True,
                generation_failures=3)
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_source",
                              return_value=str(models)):
                ok, _score, reason = promote_adapters.check("voice", {"voice": 0.40})
            self.assertFalse(ok, "a median over surviving lines is not the "
                                 "held-out evidence promotion claims")
            self.assertIn("generation failure", reason)

    def test_a_passing_gate_is_still_promoted(self):
        """The guard must not refuse what it was always meant to accept."""
        with tempfile.TemporaryDirectory() as root:
            gates, models = self._gate(
                root, median_ecapa=0.70, threshold=0.45, passed=True,
                generation_failures=0)
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_source",
                              return_value=str(models)):
                ok, _score, _reason = promote_adapters.check("voice", {"voice": 0.40})
            self.assertTrue(ok)

    def test_a_gate_without_an_explicit_verdict_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            gates, models = self._gate(
                root, median_ecapa=0.70, threshold=0.45,
                generation_failures=0)
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_source",
                              return_value=str(models)):
                ok, _score, reason = promote_adapters.check(
                    "voice", {"voice": 0.40})
            self.assertFalse(ok)
            self.assertIn("missing", reason)

    def test_reference_rank_campaign_selects_its_own_gate_prefix(self):
        original = promote_adapters.GATE_PREFIX
        try:
            with patch.object(sys, "argv", [
                    "promote_adapters.py", "--gate-campaign",
                    "reference-rank1", "--adapters", "voice"]), \
                 patch.object(promote_adapters, "promote", return_value=0) as run:
                self.assertEqual(0, promote_adapters.main())
            self.assertEqual("gate_reference_rank1__",
                             promote_adapters.GATE_PREFIX)
            run.assert_called_once()
        finally:
            promote_adapters.GATE_PREFIX = original


class UnseenCampaignTests(unittest.TestCase):
    """The unseen campaign compares the two arms scored on the same clips
    neither adapter trained on; the shipped-score table is not consulted."""
    def _pair(self, root, clean, shipped, failures=0):
        gates = Path(root) / "gates"; gates.mkdir()
        models = Path(root) / "models"; (models / "voice").mkdir(parents=True)
        write_test_adapter(models)
        for arm, score in (("clean", clean), ("shipped", shipped)):
            (gates / f"unseen_gate__voice__{arm}.json").write_text(json.dumps({
                "adapter": "retrain/voice/adapter" if arm == "clean" else "lora_models/voice",
                "median_ecapa": score, "lines": 20, "threshold": 0.45,
                "generation_failures": failures if arm == "shipped" else 0,
                "passed": score >= 0.45}))
        return gates, models

    def _check(self, root, clean, shipped, failures=0):
        gates, models = self._pair(root, clean, shipped, failures)
        with patch.object(promote_adapters, "GATES", str(gates)), \
             patch.object(promote_adapters, "MODELS", str(models)), \
             patch.object(promote_adapters, "GATE_PREFIX", promote_adapters.UNSEEN_PREFIX), \
             patch.object(promote_adapters, "get_adapter_source", return_value=str(models)):
            # a rigged shipped score far above both arms must be ignored
            return promote_adapters.check("voice", {"voice": 0.99})

    def test_clean_beating_shipped_on_unseen_clips_is_promoted(self):
        with tempfile.TemporaryDirectory() as root:
            ok, score, reason = self._check(root, clean=0.6865, shipped=0.6576)
        self.assertTrue(ok, reason); self.assertEqual(0.6865, score); self.assertIn("0.658", reason)

    def test_clean_not_beating_shipped_on_unseen_clips_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            ok, _score, reason = self._check(root, clean=0.5693, shipped=0.5693)
        self.assertFalse(ok); self.assertIn("unseen", reason)

    def test_a_shipped_arm_with_generation_failures_blocks_the_comparison(self):
        with tempfile.TemporaryDirectory() as root:
            ok, _score, reason = self._check(root, clean=0.70, shipped=0.50, failures=1)
        self.assertFalse(ok); self.assertIn("no shipped arm", reason)

    def test_discovery_yields_bare_names_from_the_clean_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            gates, _ = self._pair(root, 0.6, 0.5)
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "GATE_PREFIX", promote_adapters.GATE_PREFIX), \
                 patch.object(sys, "argv", ["promote_adapters.py", "--gate-campaign", "unseen", "--dry-run"]), \
                 patch.object(promote_adapters, "promote", return_value=0) as run:
                promote_adapters.main()
            run.assert_called_once(); self.assertEqual(["voice"], run.call_args[0][0])


class GateCampaignTests(unittest.TestCase):
    """A campaign must not be addable in one place and not the other.

    The gate prefix lived in an if/else beside a separate argparse `choices`
    tuple. reference-rank2 was added to neither, so six rank-2 gates were
    written, one passed, and the promoter could not see any of them - it went
    on reading gate_promote__ and reported "no gate artifact" for adapters
    that had one. One table now feeds both.
    """

    def test_every_campaign_is_selectable_and_has_a_distinct_prefix(self):
        campaigns = promote_adapters.GATE_CAMPAIGNS
        self.assertIn("reference-rank2", campaigns)
        self.assertEqual(len(campaigns), len(set(campaigns.values())),
                         "two campaigns reading the same prefix would promote "
                         "each other's evidence")
        for prefix in campaigns.values():
            self.assertTrue(prefix.endswith("__"), prefix)

    def test_the_parser_offers_exactly_the_table(self):
        """argparse must not drift from the table it is meant to expose."""
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--gate-campaign",
                            choices=tuple(promote_adapters.GATE_CAMPAIGNS))
        for name in promote_adapters.GATE_CAMPAIGNS:
            self.assertEqual(name, parser.parse_args(
                [f"--gate-campaign={name}"]).gate_campaign)

    def test_the_rank2_retrain_directory_is_a_permitted_source(self):
        """A gate the promoter can read but whose adapter it cannot find is
        the same dead end one step later."""
        self.assertIn(promote_adapters.REFERENCE_RANK2_SOURCE,
                      promote_adapters.retrain_sources(),
                      "reference-rank2 resolves gates but its retrain "
                      "directory is not a permitted source, so promotion "
                      "would refuse everything it gated")

    def test_the_goal27_small_retrain_directory_is_a_permitted_source(self):
        """Same dead end as rank 2, one retrain later: on 2026-09-28 three
        voices gated under goal27_small_20260928 beat their shipped scores
        (0.560->0.605, 0.581->0.631, 0.558->0.611) and were refused as "no
        retrained adapter on disk"."""
        self.assertIn(promote_adapters.GOAL27_SMALL_SOURCE,
                      promote_adapters.retrain_sources())

    def test_a_gated_adapter_under_goal27_small_resolves(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = os.path.join(tmp, "goal27_small_20260928", "v", "adapter")
            os.makedirs(adapter)
            with patch.object(promote_adapters, "GOAL27_SMALL_SOURCE",
                              os.path.dirname(os.path.dirname(adapter))), \
                 patch.object(promote_adapters, "gate_result",
                              return_value={"adapter": adapter}):
                self.assertEqual(os.path.realpath(adapter),
                                 promote_adapters.get_adapter_source("v"))

    def test_the_source_list_follows_patched_constants(self):
        """It was a module-level tuple, which snapshots the roots at import.

        That made it a second place the list lived, and it silently defeated
        every test that points the roots at a temporary directory - the real
        code kept resolving against the repo while the test thought it was
        sandboxed."""
        with patch.object(promote_adapters, "REFERENCE_RANK2_SOURCE", "/tmp/x"):
            self.assertIn("/tmp/x", promote_adapters.retrain_sources())


class RollbackRevertsManifestTests(unittest.TestCase):
    """A rollback that leaves the retrained score in the manifest sets a
    phantom baseline: `shipped_scores` prefers manifest `gate_ecapa`, and
    `check` refuses anything that does not beat it, so the next honest
    improvement gets rejected against a number the shipped weights lack."""

    def test_rollback_restores_the_pre_promotion_score(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root, "models")
            backups = Path(root, "backups")
            Path(models, "voice").mkdir(parents=True)
            Path(models, "voice", "adapter_model.safetensors").write_text("new")
            Path(models, "manifest.json").write_text(json.dumps([
                {"id": "voice", "gate_ecapa": 0.71, "retrained_at": "stamp",
                 "sample_count": 120}]), encoding="utf-8")
            # the backup holds the originals
            backup = Path(backups, "stamp", "voice")
            backup.mkdir(parents=True)
            Path(backup, "adapter_model.safetensors").write_text("old")
            Path(backup, "training_meta.json").write_text(
                json.dumps({"num_samples": 200}), encoding="utf-8")
            Path(backups, "stamp.json").write_text(json.dumps({
                "promoted_at": "stamp",
                "adapters": [{"adapter": "voice", "gate_ecapa": 0.71,
                              "shipped_ecapa": 0.63}]}), encoding="utf-8")

            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)):
                promote_adapters.rollback("stamp")
                manifest = json.loads(Path(models, "manifest.json").read_text())
                self.assertEqual(0.63, manifest[0]["gate_ecapa"],
                                 "the baseline must go back to the score the "
                                 "restored weights actually earned")
                self.assertNotIn("retrained_at", manifest[0])
                self.assertEqual(200, manifest[0]["sample_count"],
                                 "training_meta fields come back too")
                self.assertEqual("old", Path(models, "voice",
                                             "adapter_model.safetensors").read_text())
                # and the restored baseline is what the next promotion sees
                self.assertEqual(0.63, promote_adapters.shipped_scores()["voice"])

    def test_a_missing_receipt_drops_the_score_rather_than_keeping_it(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root, "models")
            backups = Path(root, "backups")
            Path(models, "voice").mkdir(parents=True)
            Path(models, "manifest.json").write_text(json.dumps([
                {"id": "voice", "gate_ecapa": 0.71}]), encoding="utf-8")
            Path(backups, "stamp", "voice").mkdir(parents=True)
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)):
                promote_adapters.rollback("stamp")
            manifest = json.loads(Path(models, "manifest.json").read_text())
            self.assertNotIn("gate_ecapa", manifest[0],
                             "with no receipt, fall back to the measured "
                             "fidelity file rather than a stale score")

    def test_rollback_stages_every_backup_before_replacing_live_adapters(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root, "models")
            backups = Path(root, "backups", "stamp")
            models.mkdir()
            backups.mkdir(parents=True)
            for name in ("first", "second"):
                Path(models, name).mkdir()
                Path(models, name, "weights").write_text("live " + name)
                Path(backups, name).mkdir()
                Path(backups, name, "weights").write_text("backup " + name)
            original_copy = promote_adapters.shutil.copytree

            def fail_second(source, target, *args, **kwargs):
                if Path(source).name == "second":
                    raise OSError("backup unreadable")
                return original_copy(source, target, *args, **kwargs)

            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups.parent)), \
                 patch.object(promote_adapters.shutil, "copytree", side_effect=fail_second):
                with self.assertRaisesRegex(OSError, "backup unreadable"):
                    promote_adapters.rollback("stamp")
            for name in ("first", "second"):
                self.assertEqual("live " + name, Path(models, name, "weights").read_text())

    def test_rollback_rejects_non_directory_backup_before_replacement(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root, "models")
            backups = Path(root, "backups", "stamp")
            Path(models, "voice").mkdir(parents=True)
            Path(models, "voice", "weights").write_text("live")
            backups.mkdir(parents=True)
            Path(backups, "voice").write_text("broken")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups.parent)):
                with self.assertRaisesRegex(ValueError, "invalid rollback adapter"):
                    promote_adapters.rollback("stamp")
            self.assertEqual("live", Path(models, "voice", "weights").read_text())




class EcapaPairPathTest(unittest.TestCase):
    """Paths must survive the directory change this call makes.

    ecapa_pairs runs its subprocess with cwd=APP, so a relative path the
    caller handed in is re-resolved against app/. On 2026-08-18 the re-gate
    chain passed --dataset ab_test_runtime/decontaminate/... from the repo
    root and all 67 adapters failed identically with "System error" opening
    clips that were present and readable the whole time - app/ab_test_runtime/
    was what did not exist. Two GPU hours, zero measurements, and the printed
    advice ("check the paths") pointed at the datasets rather than at the cwd.
    """

    def _sent(self, pairs, cwd):
        from experiments import library_voice_fidelity as lvf
        with patch("subprocess.run") as run, patch("os.path.exists",
                                                   return_value=True):
            run.return_value.returncode = 0
            run.return_value.stdout = "[0.9]"
            with patch("os.getcwd", return_value=cwd):
                lvf.ecapa_pairs(pairs, "/usr/bin/python3")
            return json.loads(run.call_args.kwargs["input"])

    def test_relative_pairs_are_made_absolute_before_the_subprocess(self):
        sent = self._sent([["data/a.wav", "data/b.wav"]], "/repo")
        self.assertTrue(all(os.path.isabs(p) for p in sent[0]), sent)

    def test_absolute_pairs_are_unchanged(self):
        pair = [str(Path("/abs/a.wav").resolve()), str(Path("/abs/b.wav").resolve())]
        self.assertEqual([Path(path) for path in pair],
                         [Path(path) for path in self._sent([pair], str(Path("/repo").resolve()))[0]])

    def test_no_pairs_still_returns_a_reason_not_a_silent_empty(self):
        # A metric that quietly measures nothing is the failure this whole
        # investigation keeps rediscovering.
        from experiments import library_voice_fidelity as lvf
        values, reason = lvf.ecapa_pairs([], "/usr/bin/python3")
        self.assertEqual([], values)
        self.assertIsNotNone(reason)


class GatedAdapterIdentityTests(unittest.TestCase):
    def test_unusable_explicit_gate_source_never_falls_back_to_same_name(self):
        self.assert_unusable_gate_source(use_symlink=False)

    @skip_unless_symlink
    def test_symlinked_explicit_gate_source_never_falls_back_to_same_name(self):
        self.assert_unusable_gate_source(use_symlink=True)

    def assert_unusable_gate_source(self, *, use_symlink):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            legacy = tmp / 'legacy'
            alternate = tmp / 'alternate'
            for base in (legacy, alternate):
                (base / 'voice' / 'adapter').mkdir(parents=True)
                (base / 'voice' / 'adapter' / 'adapter_model.safetensors').write_bytes(b'unrelated weights')
            outside = tmp / 'outside'
            outside.mkdir()
            missing = legacy / 'missing' / 'adapter'
            not_directory = legacy / 'file'
            not_directory.write_bytes(b'file')
            escaped = legacy / 'linked'
            if use_symlink:
                escaped.symlink_to(outside, target_is_directory=True)
            for gated in ((escaped,) if use_symlink else (missing, outside, not_directory)):
                with self.subTest(gated=gated), \
                     patch.object(promote_adapters, 'SOURCE', str(legacy)), \
                     patch.object(promote_adapters, 'retrain_sources', return_value=(str(legacy), str(alternate))), \
                     patch.object(promote_adapters, 'gate_result', return_value={'adapter': str(gated)}):
                    self.assertIsNone(promote_adapters.get_adapter_source('voice'))
            with patch.object(promote_adapters, 'SOURCE', str(legacy)), \
                 patch.object(promote_adapters, 'retrain_sources', return_value=(str(legacy), str(alternate))), \
                 patch.object(promote_adapters, 'gate_result', return_value={}):
                self.assertEqual(str(legacy / 'voice' / 'adapter'), promote_adapters.get_adapter_source('voice'))
            with patch.object(promote_adapters, 'SOURCE', str(legacy)), \
                 patch.object(promote_adapters, 'retrain_sources', return_value=(str(legacy), str(alternate))), \
                 patch.object(promote_adapters, 'gate_result', return_value={'adapter': str(alternate / 'voice' / 'adapter')}):
                self.assertEqual(str(alternate / 'voice' / 'adapter'), promote_adapters.get_adapter_source('voice'))

    def test_unavailable_gated_weights_cannot_change_production_or_publish_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            models = tmp / 'models'
            installed = models / 'voice'
            installed.mkdir(parents=True)
            weights = installed / 'adapter_model.safetensors'
            weights.write_bytes(b'installed weights')
            manifest = models / 'manifest.json'
            manifest.write_text(json.dumps([{'id': 'voice', 'gate_ecapa': 0.4}]))
            original = manifest.read_bytes()
            legacy = tmp / 'legacy'
            alternative = legacy / 'voice' / 'adapter'
            alternative.mkdir(parents=True)
            (alternative / 'adapter_model.safetensors').write_bytes(b'unverified alternative')
            gates = tmp / 'gates'
            gates.mkdir()
            (gates / 'gate_promote__voice.json').write_text(json.dumps({
                'adapter': str(legacy / 'missing' / 'adapter'), 'median_ecapa': 0.8,
                'passed': True, 'generation_failures': 0}))
            backups = tmp / 'backups'
            with patch.object(promote_adapters, 'SOURCE', str(legacy)), \
                 patch.object(promote_adapters, 'retrain_sources', return_value=(str(legacy),)), \
                 patch.object(promote_adapters, 'GATES', str(gates)), \
                 patch.object(promote_adapters, 'GATE_PREFIX', 'gate_promote__'), \
                 patch.object(promote_adapters, 'MODELS', str(models)), \
                 patch.object(promote_adapters, 'BACKUPS', str(backups)), \
                 patch.object(promote_adapters, 'shipped_scores', return_value={'voice': 0.4}):
                self.assertEqual(1, promote_adapters.promote(['voice'], 'missing-gated', False))
            self.assertEqual(b'installed weights', weights.read_bytes())
            self.assertEqual(original, manifest.read_bytes())
            self.assertFalse(backups.exists())


class UnreadablePromotionEvidenceTests(unittest.TestCase):
    def test_evidence_failures_refuse_promotion_without_touching_installed_artifacts(self):
        import builtins, contextlib, io
        for target, unseen_mode in (('gate', False), ('baseline', False), ('manifest', False),
                                    ('unseen', True), ('baseline', True), ('manifest', True)):
            for failure in ('permission', 'directory', 'invalid_json'):
                with self.subTest(target=target, unseen_mode=unseen_mode, failure=failure), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    models, gates, source = root / 'models', root / 'gates', root / 'source'
                    (models / 'voice').mkdir(parents=True)
                    gates.mkdir()
                    source.mkdir()
                    weights = models / 'voice' / 'adapter_model.safetensors'
                    weights.write_bytes(b'installed voice weights')
                    (source / 'adapter_model.safetensors').write_bytes(b'candidate voice weights')
                    manifest = models / 'manifest.json'
                    manifest.write_text(json.dumps([{'id': 'voice', 'gate_ecapa': 0.4}]))
                    baseline = gates / 'library_voice_fidelity_n10.json'
                    baseline.write_text(json.dumps({'results': [{'adapter': 'voice', 'ecapa': 0.4}]}))
                    prefix = promote_adapters.UNSEEN_PREFIX if unseen_mode else 'gate_promote__'
                    gate = gates / (prefix + 'voice' + ('__clean' if unseen_mode else '') + '.json')
                    gate.write_text(json.dumps({'passed': True, 'median_ecapa': 0.8, 'adapter': str(source)}))
                    unseen = gates / 'unseen_gate__voice__shipped.json'
                    unseen.write_text(json.dumps({'median_ecapa': 0.4}))
                    paths = {'gate': gate, 'baseline': baseline, 'manifest': manifest, 'unseen': unseen}
                    damaged = paths[target]
                    if failure == 'directory':
                        damaged.unlink()
                        damaged.mkdir()
                    elif failure == 'invalid_json':
                        damaged.write_text('{broken')
                    snapshot = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
                    real_open = builtins.open
                    real_os_open = os.open
                    def open_evidence(path, *args, **kwargs):
                        if failure == 'permission' and Path(path) == damaged:
                            raise PermissionError('evidence access denied')
                        return real_open(path, *args, **kwargs)
                    def os_open_evidence(path, *args, _failure=failure, _damaged=damaged,
                                         _real_os_open=real_os_open, **kwargs):
                        if (_failure == 'permission' and not isinstance(path, int)
                                and Path(os.fsdecode(path)) == _damaged):
                            raise PermissionError('evidence access denied')
                        return _real_os_open(path, *args, **kwargs)
                    diagnostics = io.StringIO()
                    with patch.object(promote_adapters, 'MODELS', str(models)), \
                         patch.object(promote_adapters, 'GATES', str(gates)), \
                         patch.object(promote_adapters, 'BACKUPS', str(root / 'backups')), \
                         patch.object(promote_adapters, 'GATE_PREFIX', prefix), \
                         patch.object(promote_adapters, 'get_adapter_source', return_value=str(source)), \
                         patch('builtins.open', side_effect=open_evidence), \
                         patch('os.open', side_effect=os_open_evidence), \
                         contextlib.redirect_stderr(diagnostics):
                        self.assertEqual(1, promote_adapters.promote(['voice'], 'refused', False))
                    self.assertIn('evidence', diagnostics.getvalue())
                    assert_directory_payload_names(self, models, ['manifest.json', 'voice'],
                                                   lock_targets=[manifest])
                    self.assertEqual(snapshot,
                                     {p.relative_to(root): p.read_bytes() for p in root.rglob('*')
                                      if p.is_file() and p != Path(str(manifest) + '.lock')})
                    self.assertFalse((root / 'backups').exists())

    def test_gate_documents_must_be_objects(self):
        for invalid in ([], 'gate', 1, None):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as tmp:
                gates = Path(tmp)
                (gates / 'gate_promote__voice.json').write_text(json.dumps(invalid))
                (gates / 'unseen_gate__voice__shipped.json').write_text(json.dumps(invalid))
                with patch.object(promote_adapters, 'GATES', str(gates)), \
                     patch.object(promote_adapters, 'GATE_PREFIX', 'gate_promote__'):
                    self.assertIsNone(promote_adapters.gate_result('voice'))
                    self.assertIsNone(promote_adapters.shipped_unseen_score('voice'))
                    self.assertFalse(promote_adapters.check('voice', {'voice': 0.4})[0])


class RollbackMissingMetadataTests(unittest.TestCase):
    def test_revert_removes_promoted_fields_missing_from_original_metadata(self):
        fields = ("epochs_run", "epoch_losses", "final_loss", "best_loss",
                  "sample_count", "lora_r", "lr")
        for original in ({}, {"epochs_run": 2, "lr": 0.001},
                         {"num_samples": 17}, {"sample_count": 9, "num_samples": 17}):
            with self.subTest(original=original), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                backups = Path(tmp, "backups")
                models.mkdir()
                backup = backups / "stamp" / "voice"
                backup.mkdir(parents=True)
                metadata = backup / "training_meta.json"
                metadata.write_text(json.dumps(original))
                prior_metadata = metadata.read_bytes()
                receipt = backups / "stamp.json"
                receipt.write_text(json.dumps({"adapters": [{"adapter": "voice", "shipped_ecapa": 0.6}]}))
                prior_receipt = receipt.read_bytes()
                promoted = {"id": "voice", "description": "keep", "retrained_at": "stamp", "gate_ecapa": 0.9,
                            **{field: [9] if field == "epoch_losses" else 9 for field in fields}}
                untouched = {"id": "other", "epochs_run": 77, "retrained_at": "other-stamp"}
                manifest = models / "manifest.json"
                manifest.write_text(json.dumps([promoted, untouched]))
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    self.assertEqual(1, promote_adapters.revert_manifest({"voice"}, "stamp"))
                entries = json.loads(manifest.read_text())
                expected = {"id": "voice", "description": "keep", "gate_ecapa": 0.6}
                expected.update({field: original[field] for field in fields if field in original})
                if "num_samples" in original:
                    expected["sample_count"] = original["num_samples"]
                self.assertEqual(expected, entries[0])
                self.assertEqual(untouched, entries[1])
                self.assertEqual(prior_metadata, metadata.read_bytes())
                self.assertEqual(prior_receipt, receipt.read_bytes())


class PromoteAdaptersJsonSafetyTests(unittest.TestCase):
    """Strict JSON depth, finiteness, key uniqueness, and shape guards (#4128)."""

    def test_revert_manifest_handles_malformed_and_non_dict_receipts(self):
        deep_65 = "[" * 65 + "]" * 65
        deep_1200 = "[" * 1200 + "]" * 1200
        deep_behind_shallow = '{"ok": [1], "deep": ' + "[" * 64 + "]" * 64 + "}"
        bad_receipts = (
            "[]",
            "123",
            "true",
            "false",
            "null",
            '"receipt"',
            '{"adapters": "bad"}',
            '{"adapters": null}',
            '{"adapters": [123]}',
            '{"adapters": [{"adapter": 123, "shipped_ecapa": 0.5}, {"adapter": "voice", "shipped_ecapa": 0.6}]}',
            '{"adapters": [{"adapter": "", "shipped_ecapa": 0.5}, {"adapter": "voice", "shipped_ecapa": 0.6}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": true}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": false}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": "0.5"}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": NaN}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": Infinity}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": -Infinity}]}',
            '{"adapters": [{"adapter": "voice", "shipped_ecapa": 1e309}]}',
            '{"adapters": [], "adapters": [{"adapter": "voice", "shipped_ecapa": 0.6}]}',
            deep_65,
            deep_1200,
            deep_behind_shallow,
        )
        for idx, payload in enumerate(bad_receipts):
            with self.subTest(case=idx, payload=payload[:60]), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                backups = Path(tmp, "backups")
                models.mkdir()
                backups.mkdir()
                manifest = models / "manifest.json"
                untouched = {"id": "other", "gate_ecapa": 0.55}
                manifest.write_text(json.dumps([
                    {"id": "voice", "gate_ecapa": 0.88, "retrained_at": "stamp"},
                    untouched,
                ]), encoding="utf-8")
                (backups / "stamp.json").write_text(payload, encoding="utf-8")
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    self.assertEqual(1, promote_adapters.revert_manifest({"voice"}, "stamp"))
                entries = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual({"id": "voice"}, entries[0])
                self.assertEqual(untouched, entries[1])
                with self.assertRaises(ValueError):
                    promote_adapters._load_receipt_previous_scores(str(backups / "stamp.json"))

    def test_revert_manifest_handles_malformed_and_non_dict_training_meta(self):
        deep_65 = "{" * 65 + "}" * 65
        deep_1200 = "[" * 1200 + "]" * 1200
        deep_behind_shallow = '{"ok": [1], "deep": ' + "[" * 64 + "]" * 64 + "}"
        bad_metas = (
            "123",
            "[]",
            '["lr"]',
            '"lr"',
            "true",
            "false",
            "null",
            '{"epochs_run": true}',
            '{"sample_count": false}',
            '{"num_samples": 1.5}',
            '{"lora_r": "8"}',
            '{"final_loss": true}',
            '{"best_loss": "2.5"}',
            '{"lr": []}',
            '{"epoch_losses": 123}',
            '{"epoch_losses": [true]}',
            '{"epoch_losses": {"1": "bad"}}',
            '{"final_loss": NaN}',
            '{"best_loss": Infinity}',
            '{"lr": 1e309}',
            '{"num_samples": 10, "num_samples": 20}',
            deep_65,
            deep_1200,
            deep_behind_shallow,
        )
        for idx, payload in enumerate(bad_metas):
            with self.subTest(case=idx, payload=payload[:60]), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                backups = Path(tmp, "backups")
                models.mkdir()
                (backups / "stamp" / "voice").mkdir(parents=True)
                manifest = models / "manifest.json"
                manifest.write_text(json.dumps([
                    {"id": "voice", "gate_ecapa": 0.88, "retrained_at": "stamp",
                     "sample_count": 120, "lr": 0.001},
                ]), encoding="utf-8")
                (backups / "stamp.json").write_text(json.dumps({
                    "adapters": [{"adapter": "voice", "shipped_ecapa": 0.61}],
                }), encoding="utf-8")
                (backups / "stamp" / "voice" / "training_meta.json").write_text(
                    payload, encoding="utf-8")
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    self.assertEqual(1, promote_adapters.revert_manifest({"voice"}, "stamp"))
                entries = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual(
                    {"id": "voice", "gate_ecapa": 0.61, "sample_count": 120, "lr": 0.001},
                    entries[0],
                )

    def test_update_manifest_rejects_malformed_training_meta_and_preserves_manifest(self):
        deep_65 = "[" * 65 + "]" * 65
        deep_1200 = "[" * 1200 + "]" * 1200
        deep_behind_shallow = '{"ok": [1], "deep": ' + "[" * 64 + "]" * 64 + "}"
        bad_metas = (
            "123",
            "[]",
            '["lr"]',
            '"lr"',
            "true",
            "false",
            "null",
            '{"epochs_run": true}',
            '{"sample_count": 1.5}',
            '{"num_samples": false}',
            '{"lora_r": "8"}',
            '{"final_loss": true}',
            '{"best_loss": "2.5"}',
            '{"lr": []}',
            '{"epoch_losses": 123}',
            '{"epoch_losses": [true]}',
            '{"epoch_losses": {"1": false}}',
            '{"final_loss": NaN}',
            '{"best_loss": Infinity}',
            '{"lr": -1e309}',
            '{"num_samples": 10, "num_samples": 20}',
            deep_65,
            deep_1200,
            deep_behind_shallow,
        )
        for idx, payload in enumerate(bad_metas):
            with self.subTest(case=idx, payload=payload[:60]), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                source = Path(tmp, "source")
                models.mkdir()
                source.mkdir()
                manifest = models / "manifest.json"
                manifest.write_text(json.dumps([
                    {"id": "voice", "sample_count": 200},
                ]), encoding="utf-8")
                before = manifest.read_bytes()
                (source / "training_meta.json").write_text(payload, encoding="utf-8")
                with patch.object(promote_adapters, "MODELS", str(models)):
                    with self.assertRaises(ValueError):
                        promote_adapters.update_manifest(
                            {"voice": 0.9}, "stamp", source_paths={"voice": str(source)})
                self.assertEqual(before, manifest.read_bytes())

    def test_update_manifest_rejects_nonfinite_and_bool_scores(self):
        for bad_score in (True, False, float("nan"), float("inf"), float("-inf"), "0.9", 10 ** 400):
            with self.subTest(score=bad_score), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                models.mkdir()
                manifest = models / "manifest.json"
                manifest.write_text(json.dumps([{"id": "voice"}]), encoding="utf-8")
                before = manifest.read_bytes()
                with patch.object(promote_adapters, "MODELS", str(models)):
                    with self.assertRaises(ValueError):
                        promote_adapters.update_manifest(
                            {"voice": bad_score}, "stamp", source_paths={})
                self.assertEqual(before, manifest.read_bytes())

    def test_update_and_revert_manifest_reject_malformed_manifests(self):
        deep_65 = "[" * 65 + "]" * 65
        deep_1200 = "[" * 1200 + "]" * 1200
        deep_behind_shallow = '[{"id": "voice", "ok": [1], "deep": ' + "[" * 63 + "]" * 63 + "}]"
        bad_manifests = (
            "{}",
            "123",
            "true",
            "null",
            '"manifest"',
            "[123]",
            '["voice"]',
            '[{"id": "voice", "gate_ecapa": NaN}]',
            '[{"id": "voice", "gate_ecapa": Infinity}]',
            '[{"id": "voice", "gate_ecapa": 1e309}]',
            '[{"id": "voice", "id": "other"}]',
            deep_65,
            deep_1200,
            deep_behind_shallow,
        )
        for idx, payload in enumerate(bad_manifests):
            with self.subTest(case=idx, payload=payload[:60]), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                backups = Path(tmp, "backups")
                models.mkdir()
                backups.mkdir()
                manifest = models / "manifest.json"
                manifest.write_text(payload, encoding="utf-8")
                before = manifest.read_bytes()
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    with self.assertRaises(ValueError):
                        promote_adapters.update_manifest({"voice": 0.9}, "stamp", source_paths={})
                    with self.assertRaises(ValueError):
                        promote_adapters.revert_manifest({"voice"}, "stamp")
                self.assertEqual(before, manifest.read_bytes())

        # When adapter_id_aliases.json exists, get_adapter_id_map_locked() skips manifest.json,
        # so _load_manifest_entries_locked() must still reject non-list and non-dict rows with ValueError.
        for payload in ("{}", "123", "[123]"):
            with self.subTest(aliases_present_manifest=payload), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp, "models")
                backups = Path(tmp, "backups")
                models.mkdir()
                backups.mkdir()
                (models / "adapter_id_aliases.json").write_text(
                    json.dumps({"version": 1, "aliases": {}}), encoding="utf-8")
                manifest = models / "manifest.json"
                manifest.write_text(payload, encoding="utf-8")
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    with self.assertRaises(ValueError):
                        promote_adapters.update_manifest({"voice": 0.9}, "stamp", source_paths={})
                    with self.assertRaises(ValueError):
                        promote_adapters.revert_manifest({"voice"}, "stamp")

    def test_shipped_scores_rejects_malformed_deep_nonfinite_and_duplicate_inputs(self):
        import contextlib
        import io
        deep_65 = "[" * 65 + "]" * 65
        deep_1200 = "[" * 1200 + "]" * 1200
        deep_behind_shallow = '{"ok": [1], "results": [], "deep": ' + "[" * 64 + "]" * 64 + "}"
        bad_fidelities = (
            "[]",
            "123",
            "true",
            "null",
            '{"results": "abc"}',
            '{"results": ""}',
            '{"results": {}}',
            '{"results": {"voice": 0.4}}',
            '{"results": [123]}',
            '{"results": [{"adapter": 123, "ecapa": 0.4}]}',
            '{"results": [{"adapter": "", "ecapa": 0.4}]}',
            '{"results": [{"adapter": "voice", "ecapa": true}]}',
            '{"results": [{"adapter": "voice", "ecapa": false}]}',
            '{"results": [{"adapter": "voice", "ecapa": "0.4"}]}',
            '{"results": [{"adapter": "voice", "ecapa": NaN}]}',
            '{"results": [{"adapter": "voice", "ecapa": Infinity}]}',
            '{"results": [{"adapter": "voice", "ecapa": 1e309}]}',
            '{"results": [], "results": [{"adapter": "voice", "ecapa": 0.4}]}',
            deep_65,
            deep_1200,
            deep_behind_shallow,
        )
        for idx, payload in enumerate(bad_fidelities):
            with self.subTest(kind="fidelity", case=idx, payload=payload[:60]), \
                 tempfile.TemporaryDirectory() as tmp:
                gates = Path(tmp, "gates")
                models = Path(tmp, "models")
                gates.mkdir()
                models.mkdir()
                (gates / "library_voice_fidelity_n10.json").write_text(payload, encoding="utf-8")
                stderr = io.StringIO()
                with patch.object(promote_adapters, "GATES", str(gates)), \
                     patch.object(promote_adapters, "MODELS", str(models)), \
                     contextlib.redirect_stderr(stderr):
                    self.assertIsNone(promote_adapters.shipped_scores())
                self.assertIn("shipped-score evidence", stderr.getvalue())

        bad_manifests = (
            "{}",
            "123",
            "[123]",
            '[{"id": 123, "gate_ecapa": 0.7}]',
            '[{"id": "", "gate_ecapa": 0.7}]',
            '[{"id": "voice", "gate_ecapa": true}]',
            '[{"id": "voice", "gate_ecapa": false}]',
            '[{"id": "voice", "gate_ecapa": "0.7"}]',
            '[{"id": "voice", "gate_ecapa": NaN}]',
            '[{"id": "voice", "gate_ecapa": Infinity}]',
            '[{"id": "voice", "gate_ecapa": 1e309}]',
            '[{"id": "voice", "gate_ecapa": 0.7, "gate_ecapa": 0.2}]',
            deep_65,
            deep_1200,
            '[{"id": "voice", "ok": [1], "deep": ' + "[" * 63 + "]" * 63 + "}]",
        )
        for idx, payload in enumerate(bad_manifests):
            with self.subTest(kind="manifest", case=idx, payload=payload[:60]), \
                 tempfile.TemporaryDirectory() as tmp:
                gates = Path(tmp, "gates")
                models = Path(tmp, "models")
                gates.mkdir()
                models.mkdir()
                (gates / "library_voice_fidelity_n10.json").write_text(
                    json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}),
                    encoding="utf-8")
                (models / "manifest.json").write_text(payload, encoding="utf-8")
                stderr = io.StringIO()
                with patch.object(promote_adapters, "GATES", str(gates)), \
                     patch.object(promote_adapters, "MODELS", str(models)), \
                     contextlib.redirect_stderr(stderr):
                    self.assertIsNone(promote_adapters.shipped_scores())
                self.assertIn("shipped-score evidence", stderr.getvalue())

        with self.subTest(kind="deep_aliases"), tempfile.TemporaryDirectory() as tmp:
            gates = Path(tmp, "gates")
            models = Path(tmp, "models")
            gates.mkdir()
            models.mkdir()
            (gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}),
                encoding="utf-8")
            (models / "manifest.json").write_text(
                json.dumps([{"id": "voice", "gate_ecapa": 0.7}]),
                encoding="utf-8")
            (models / "adapter_id_aliases.json").write_text(deep_1200, encoding="utf-8")
            stderr = io.StringIO()
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 contextlib.redirect_stderr(stderr):
                self.assertIsNone(promote_adapters.shipped_scores())
            self.assertIn("shipped-score evidence", stderr.getvalue())

        # With a valid alias registry present, empty or non-string manifest ids must still be rejected.
        for bad_manifest in ('[{"id": "", "gate_ecapa": 0.7}]', '[{"id": 123, "gate_ecapa": 0.7}]'):
            with self.subTest(kind="manifest_with_aliases", payload=bad_manifest), \
                 tempfile.TemporaryDirectory() as tmp:
                gates = Path(tmp, "gates")
                models = Path(tmp, "models")
                gates.mkdir()
                models.mkdir()
                (gates / "library_voice_fidelity_n10.json").write_text(
                    json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}),
                    encoding="utf-8")
                (models / "adapter_id_aliases.json").write_text(
                    json.dumps({"version": 1, "aliases": {}}), encoding="utf-8")
                (models / "manifest.json").write_text(bad_manifest, encoding="utf-8")
                stderr = io.StringIO()
                with patch.object(promote_adapters, "GATES", str(gates)), \
                     patch.object(promote_adapters, "MODELS", str(models)), \
                     contextlib.redirect_stderr(stderr):
                    self.assertIsNone(promote_adapters.shipped_scores())
                self.assertIn("shipped-score evidence", stderr.getvalue())

    def test_recover_publication_locked_rejects_deep_nonfinite_bool_and_unhashable_journals(self):
        deep_65 = "[" * 65 + "]" * 65
        deep_1200 = "[" * 1200 + "]" * 1200
        deep_behind_shallow = '{"ok": [1], "deep": ' + "[" * 64 + "]" * 64 + "}"
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, "models")
            backups = Path(tmp, "backups")
            models.mkdir()
            backups.mkdir()
            valid_base = {
                "version": 1,
                "operation": "promotion",
                "status": "committed",
                "stamp": "stamp",
                "workspace": ".promotion-abc",
                "backup_root": os.path.realpath(str(backups)),
                "names": ["voice"],
                "manifest_present": True,
                "manifest_sha256": "0" * 64,
                "original_bundle_sha256": {"voice": "1" * 64},
            }
            bad_journals = (
                deep_65,
                deep_1200,
                deep_behind_shallow,
                "[]",
                "123",
                "null",
                '"journal"',
                json.dumps({**valid_base, "version": True}),
                json.dumps({**valid_base, "names": [[]]}),
                json.dumps({**valid_base, "names": [{}]}),
                json.dumps({**valid_base, "names": [123]}),
                json.dumps({**valid_base, "extra": float("nan")}),
                json.dumps({**valid_base, "extra": float("inf")}),
                '{"version": 1, "version": 1, "operation": "promotion", "status": "committed", '
                f'"stamp": "stamp", "workspace": ".promotion-abc", "backup_root": {json.dumps(os.path.realpath(str(backups)))}, '
                '"names": ["voice"]}',
                '{"version": 1, "operation": "promotion", "status": "committed", "stamp": "stamp", '
                f'"workspace": ".promotion-abc", "backup_root": {json.dumps(os.path.realpath(str(backups)))}, '
                '"names": ["voice"], "extra": 1e309}',
            )
            journal_path = models / promote_adapters.CLI_PUBLICATION_JOURNAL
            for idx, payload in enumerate(bad_journals):
                with self.subTest(case=idx, payload=payload[:60]):
                    journal_path.write_text(payload, encoding="utf-8")
                    before = journal_path.read_bytes()
                    with patch.object(promote_adapters, "MODELS", str(models)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)):
                        with self.assertRaises(ValueError):
                            promote_adapters._recover_publication_locked()
                    self.assertEqual(before, journal_path.read_bytes())

    def test_gate_evidence_promote_check_and_source_handle_deep_duplicate_and_bad_types(self):
        import contextlib
        import io
        deep_65 = '{"passed": true, "median_ecapa": 0.9, "junk": ' + "[" * 64 + "]" * 64 + "}"
        deep_1200 = '{"passed": true, "median_ecapa": 0.9, "junk": ' + "[" * 1200 + "]" * 1200 + "}"
        duplicate_keys = '{"passed": false, "passed": true, "median_ecapa": 0.9, "generation_failures": 0}'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gates = root / "gates"
            models = root / "models"
            source = root / "source"
            backups = root / "backups"
            gates.mkdir()
            (models / "voice").mkdir(parents=True)
            write_test_adapter(models / "voice", value=1)
            write_test_adapter(source, value=2)
            (models / "manifest.json").write_text(
                json.dumps([{"id": "voice", "gate_ecapa": 0.4}]), encoding="utf-8")
            (gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}), encoding="utf-8")
            manifest_before = (models / "manifest.json").read_bytes()
            for label, payload in (("deep_65", deep_65), ("deep_1200", deep_1200),
                                   ("duplicate_keys", duplicate_keys)):
                with self.subTest(label=label):
                    gate_file = gates / "gate_promote__voice.json"
                    gate_file.write_text(payload, encoding="utf-8")
                    stderr = io.StringIO()
                    with patch.object(promote_adapters, "GATES", str(gates)), \
                         patch.object(promote_adapters, "MODELS", str(models)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)), \
                         patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                         patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                         contextlib.redirect_stderr(stderr), \
                         contextlib.redirect_stdout(io.StringIO()):
                        self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))
                        self.assertEqual(1, promote_adapters.promote(["voice"], "stamp", False))
                    self.assertEqual(manifest_before, (models / "manifest.json").read_bytes())
                    self.assertFalse(backups.exists())

            legacy = root / "legacy"
            (legacy / "voice" / "adapter").mkdir(parents=True)
            with patch.object(promote_adapters, "SOURCE", str(legacy)), \
                 patch.object(promote_adapters, "retrain_sources", return_value=(str(legacy),)):
                for bad_gate in ([], 123, {"adapter": 123}, {"adapter": True}, {"adapter": False},
                                 {"adapter": 0}, {"adapter": ["x"]}, {"adapter": "bad\x00path"}):
                    with self.subTest(bad_gate=bad_gate):
                        self.assertIsNone(promote_adapters.get_adapter_source("voice", gate=bad_gate))

            for bad_gate in ([], 123, "gate"):
                with self.subTest(check_gate=bad_gate):
                    ok, score, _reason = promote_adapters.check("voice", {"voice": 0.4}, gate=bad_gate)
                    self.assertFalse(ok)
                    self.assertIsNone(score)
                    self.assertIsNone(promote_adapters.get_shipped_unseen_score(bad_gate))

            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(source)):
                ok_valid, _score, _reason = promote_adapters.check(
                    "voice", {"voice": 0.4},
                    gate={"passed": True, "median_ecapa": 0.8, "generation_failures": 0})
                self.assertTrue(ok_valid)
                for bad_failures in (True, False, -1, "0", 0.5, []):
                    gate = {"passed": True, "median_ecapa": 0.8, "generation_failures": bad_failures}
                    with self.subTest(bad_failures=bad_failures):
                        ok, _score, reason = promote_adapters.check("voice", {"voice": 0.4}, gate=gate)
                        self.assertFalse(ok)
                        self.assertIn("non-negative integer", reason)
                        self.assertIsNone(promote_adapters.get_shipped_unseen_score(gate))

            ok, _score, _reason = promote_adapters.check(
                "voice", [], gate={"passed": True, "median_ecapa": 0.8, "generation_failures": 0})
            self.assertFalse(ok)

    def test_depth_size_string_braces_and_valid_training_meta_parity(self):
        self.assertEqual(64, promote_adapters.MAX_JSON_DEPTH)
        self.assertEqual(16 * 1024 * 1024, promote_adapters.MAX_JSON_BYTES)

        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, "models")
            source = Path(tmp, "source")
            backups = Path(tmp, "backups")
            gates = Path(tmp, "gates")
            for folder in (models, source, backups, gates):
                folder.mkdir()

            # Depth 64 is accepted (1 outer dict + 63 nested lists = 64 containers),
            # while depth 65 is rejected. Brackets inside strings do not count.
            depth_64 = '{"num_samples": 42, "str": "' + "[" * 300 + '\\"{{{", "nest": ' + "[" * 63 + "]" * 63 + "}"
            depth_65_after_escaped_backslash = '{"num_samples": 42, "s": "ok\\\\", "nest": ' + "[" * 64 + "]" * 64 + "}"
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([
                {"note": "no-id-row"},
                {"id": "voice", "sample_count": 10},
            ]), encoding="utf-8")

            (source / "training_meta.json").write_text(depth_64, encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)):
                promote_adapters.update_manifest({"voice": 0.85}, "stamp", source_paths={"voice": str(source)})
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual({"note": "no-id-row"}, rows[0])
            self.assertEqual(42, rows[1]["sample_count"])

            before = manifest.read_bytes()
            (source / "training_meta.json").write_text(depth_65_after_escaped_backslash, encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)):
                with self.assertRaises(ValueError):
                    promote_adapters.update_manifest({"voice": 0.85}, "stamp", source_paths={"voice": str(source)})
            self.assertEqual(before, manifest.read_bytes())

            # File size boundary: exact limit accepted, limit + 1 rejected.
            manifest_size = len(manifest.read_bytes())
            exact_limit = max(manifest_size, 64) + 32
            base_meta = json.dumps({"num_samples": 12}).encode("utf-8")
            exact_meta = base_meta + b" " * (exact_limit - len(base_meta))
            self.assertEqual(exact_limit, len(exact_meta))
            (source / "training_meta.json").write_bytes(exact_meta)
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "MAX_JSON_BYTES", exact_limit):
                promote_adapters.update_manifest({"voice": 0.86}, "stamp", source_paths={"voice": str(source)})
            self.assertEqual(12, json.loads(manifest.read_text(encoding="utf-8"))[1]["sample_count"])

            (source / "training_meta.json").write_bytes(exact_meta + b" ")
            before = manifest.read_bytes()
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "MAX_JSON_BYTES", exact_limit):
                with self.assertRaises(ValueError):
                    promote_adapters.update_manifest({"voice": 0.87}, "stamp", source_paths={"voice": str(source)})
            self.assertEqual(before, manifest.read_bytes())

            # Very deep JSON (60,000 levels) fails before json.loads on both Python 3.10 and 3.14.
            very_deep = "[" * 60000 + "]" * 60000
            (source / "training_meta.json").write_text(very_deep, encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)):
                with self.assertRaises(ValueError):
                    promote_adapters.update_manifest({"voice": 0.87}, "stamp", source_paths={"voice": str(source)})
            self.assertEqual(before, manifest.read_bytes())

            # Valid list and dict epoch_losses, None optional fields, and fidelity null ecapa stay accepted.
            for meta_doc in (
                {"epochs_run": None, "epoch_losses": {"1": 2.5, "2": 2.1},
                 "final_loss": None, "best_loss": 2.1, "lora_r": 16, "lr": 1e-4, "num_samples": 50},
                {"epochs_run": 3, "epoch_losses": [3.0, 2.4, 2.0],
                 "final_loss": 2.0, "best_loss": 2.0, "sample_count": 50, "lora_r": 8, "lr": 5e-5},
            ):
                with self.subTest(meta_doc=meta_doc):
                    (source / "training_meta.json").write_text(json.dumps(meta_doc), encoding="utf-8")
                    with patch.object(promote_adapters, "MODELS", str(models)):
                        promote_adapters.update_manifest(
                            {"voice": 0.88}, "stamp", source_paths={"voice": str(source)})
                    updated = json.loads(manifest.read_text(encoding="utf-8"))[1]
                    self.assertEqual(meta_doc["epoch_losses"], updated["epoch_losses"])
                    self.assertEqual(50, updated["sample_count"])

            (gates / "library_voice_fidelity_n10.json").write_text(json.dumps({
                "results": [{"adapter": "voice", "ecapa": None}, {"adapter": "other", "ecapa": 0.45}],
            }), encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)):
                scores = promote_adapters.shipped_scores()
            self.assertEqual({"voice": 0.88, "other": 0.45}, scores)

    def test_recursion_error_symlinks_and_pending_journal_hashes_and_promote_rollback(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            source = root / "source"
            gates = root / "gates"
            backups = root / "backups"
            for folder in (models, source, gates, backups):
                folder.mkdir()

            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([{"id": "voice", "gate_ecapa": 0.4}]), encoding="utf-8")
            gate_file = gates / "gate_promote__voice.json"
            gate_file.write_text(json.dumps({"passed": True, "median_ecapa": 0.8}), encoding="utf-8")

            # Simulated RecursionError inside json.loads, voice_manifest, and gate_campaign converts cleanly.
            with patch.object(promote_adapters.json, "loads", side_effect=RecursionError("simulated")):
                with self.assertRaises(ValueError):
                    promote_adapters._load_json_file(str(manifest))

            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_adapter_id_map_locked",
                              side_effect=RecursionError("simulated")):
                with self.assertRaises(ValueError):
                    promote_adapters.get_publication_adapter_names_locked(["voice"])

            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "get_resolved_adapter_manifest_rows_locked",
                              side_effect=RecursionError("simulated")):
                with self.assertRaises(ValueError):
                    promote_adapters.update_manifest({"voice": 0.8}, "stamp", source_paths={})

            write_test_adapter(models / "voice", value=1)
            write_test_adapter(source, value=2)
            deep_nest = []
            cursor = deep_nest
            for _ in range(63):
                nxt = []
                cursor.append(nxt)
                cursor = nxt
            # Scalar before deep sibling kills continue->break bugs in _ensure_json_container_depth.
            deep_passing_gate = {
                "passed": True,
                "median_ecapa": 0.9,
                "generation_failures": 0,
                "adapter": str(source),
                "extra": deep_nest,
            }
            deep_shipped_gate = {
                "median_ecapa": 0.4,
                "generation_failures": 0,
                "extra": deep_nest,
            }
            with self.assertRaises(ValueError):
                promote_adapters._ensure_json_container_depth(deep_passing_gate)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with patch.object(promote_adapters, "get_campaign_gate_evidence",
                                  side_effect=RecursionError("simulated")):
                    self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))
                with patch.object(promote_adapters, "get_campaign_gate_evidence",
                                  return_value=[]):
                    self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))
                with patch.object(promote_adapters, "get_campaign_gate_evidence",
                                  return_value=deep_passing_gate):
                    self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))

            # promote() catches RecursionError and deep passing dicts from get_campaign_gate_evidence_snapshot.
            import hashlib as _hashlib
            (gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}), encoding="utf-8")
            for mode in ("recursion", "deep_gate", "deep_unseen"):
                with self.subTest(mode=mode), \
                     patch.object(promote_adapters, "GATES", str(gates)), \
                     patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)), \
                     patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                     contextlib.redirect_stderr(io.StringIO()), \
                     contextlib.redirect_stdout(io.StringIO()):
                    if mode == "recursion":
                        with patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                             patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                                          side_effect=RecursionError("simulated")):
                            self.assertEqual(1, promote_adapters.promote(["voice"], "s1", False))
                    elif mode == "deep_gate":
                        gate_sha = _hashlib.sha256(gate_file.read_bytes()).hexdigest()
                        with patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                             patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                                          return_value=(deep_passing_gate, gate_sha)):
                            self.assertEqual(1, promote_adapters.promote(["voice"], "s2", False))
                    else:
                        clean_file = gates / "unseen_gate__voice__clean.json"
                        shipped_file = gates / "unseen_gate__voice__shipped.json"
                        clean_file.write_text(
                            json.dumps({"passed": True, "median_ecapa": 0.8}), encoding="utf-8")
                        shipped_file.write_text(
                            json.dumps({"median_ecapa": 0.4}), encoding="utf-8")
                        clean_sha = _hashlib.sha256(clean_file.read_bytes()).hexdigest()
                        shipped_sha = _hashlib.sha256(shipped_file.read_bytes()).hexdigest()
                        with patch.object(promote_adapters, "GATE_PREFIX", promote_adapters.UNSEEN_PREFIX), \
                             patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                                          side_effect=[
                                              ({"passed": True, "median_ecapa": 0.9,
                                                "generation_failures": 0, "adapter": str(source)}, clean_sha),
                                              (deep_shipped_gate, shipped_sha),
                                          ]):
                            self.assertEqual(1, promote_adapters.promote(["voice"], "s3", False))

            # Symlinked valid committed journal and pending journal with non-string hashes are refused.
            journal_path = models / promote_adapters.CLI_PUBLICATION_JOURNAL
            journal_path.write_text(json.dumps({
                "version": 1,
                "operation": "promotion",
                "status": "committed",
                "stamp": "stamp",
                "workspace": ".promotion-ws",
                "backup_root": os.path.realpath(str(backups)),
                "names": ["voice"],
            }), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 patch.object(promote_adapters.os.path, "islink", return_value=True):
                with self.assertRaisesRegex(ValueError, "invalid publication recovery journal"):
                    promote_adapters._recover_publication_locked()

            workspace = models / ".promotion-ws"
            for sub in ("originals", "failed", "staged"):
                (workspace / sub).mkdir(parents=True, exist_ok=True)
            snap_bytes = manifest.read_bytes()
            (workspace / "manifest.before").write_bytes(snap_bytes)
            snap_sha = _hashlib.sha256(snap_bytes).hexdigest()
            for bad_field, pattern in (
                ({"manifest_sha256": 123, "original_bundle_sha256": {"voice": "a"}}, "manifest snapshot"),
                ({"manifest_sha256": snap_sha, "original_bundle_sha256": {"voice": ""}}, "bundle hashes"),
                ({"manifest_sha256": snap_sha, "original_bundle_sha256": {"voice": 123}}, "bundle hashes"),
            ):
                with self.subTest(bad_field=bad_field):
                    journal_path.write_text(json.dumps({
                        "version": 1,
                        "operation": "promotion",
                        "status": "pending",
                        "stamp": "stamp",
                        "workspace": ".promotion-ws",
                        "backup_root": os.path.realpath(str(backups)),
                        "names": ["voice"],
                        "manifest_present": True,
                        **bad_field,
                    }), encoding="utf-8")
                    with patch.object(promote_adapters, "MODELS", str(models)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)):
                        with self.assertRaisesRegex(ValueError, pattern):
                            promote_adapters._recover_publication_locked()
            journal_path.unlink()

            # End-to-end promote() with integer training_meta.json rolls back live weights and manifest.
            (source / "training_meta.json").write_text("123", encoding="utf-8")
            weights_before = (models / "voice" / "adapter_model.safetensors").read_bytes()
            manifest_before = manifest.read_bytes()
            gate_file.write_text(json.dumps({
                "passed": True, "median_ecapa": 0.9, "generation_failures": 0, "adapter": str(source),
            }), encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    promote_adapters.promote(["voice"], "badmeta", False)
            self.assertEqual(weights_before, (models / "voice" / "adapter_model.safetensors").read_bytes())
            self.assertEqual(manifest_before, manifest.read_bytes())
            self.assertFalse((backups / "badmeta.json").exists())

    def test_regular_file_guards_secondary_json_depth_and_zero_revert_score(self):
        import contextlib
        import errno as _errno
        import io
        import stat as _stat
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            gates = root / "gates"
            backups = root / "backups"
            source = root / "source"
            for folder in (models, gates, backups, source):
                folder.mkdir()

            sample = models / "sample.json"
            sample.write_text('{"num_samples": 7}', encoding="utf-8")

            # Windows zero-inode regular files stay accepted; reparse tags/flags are rejected.
            real_lstat = os.lstat
            real_fstat = os.fstat
            def fake_stat_zero_ino(st):
                return SimpleNamespace(
                    st_mode=st.st_mode,
                    st_dev=st.st_dev,
                    st_ino=0,
                    st_size=st.st_size,
                    st_mtime_ns=st.st_mtime_ns,
                    st_file_attributes=0,
                    st_reparse_tag=0,
                )
            with patch.object(promote_adapters.os, "lstat",
                              side_effect=lambda p: fake_stat_zero_ino(real_lstat(p))), \
                 patch.object(promote_adapters.os, "fstat",
                              side_effect=lambda fd: fake_stat_zero_ino(real_fstat(fd))):
                self.assertEqual({"num_samples": 7}, promote_adapters._load_json_file(str(sample)))

            reparse_flag = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
            with patch.object(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", reparse_flag, create=True), \
                 patch.object(promote_adapters.os, "lstat", return_value=SimpleNamespace(
                     st_mode=_stat.S_IFREG | 0o644, st_dev=1, st_ino=0, st_size=1,
                     st_mtime_ns=1, st_file_attributes=reparse_flag, st_reparse_tag=0)):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    promote_adapters._load_json_file(str(sample))
            with patch.object(promote_adapters.os, "lstat", return_value=SimpleNamespace(
                st_mode=_stat.S_IFREG | 0o644, st_dev=1, st_ino=0, st_size=1,
                st_mtime_ns=1, st_file_attributes=0, st_reparse_tag=0xA0000003)):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    promote_adapters._load_json_file(str(sample))

            # Pre/post-open identity changes, pre-open size cap, and O_NOFOLLOW/O_NONBLOCK/ELOOP/ENXIO failures.
            oversized = models / "oversized.json"
            oversized.write_text('{"num_samples": 7}', encoding="utf-8")
            with patch.object(promote_adapters.os, "open", side_effect=AssertionError("must not open oversized file")):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    promote_adapters._load_json_file(str(oversized), max_bytes=4)

            seen_flags = []
            real_os_open = os.open
            def capture_open(path, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_os_open(path, flags, *args, **kwargs)
            with patch.object(promote_adapters.os, "open", side_effect=capture_open):
                promote_adapters._load_json_file(str(sample))
            expected_mask = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            self.assertEqual(expected_mask, seen_flags[0] & expected_mask)
            for err_code in (_errno.ELOOP, _errno.EISDIR, getattr(_errno, "ENXIO", _errno.ELOOP)):
                with self.subTest(err_code=err_code), \
                     patch.object(promote_adapters.os, "open", side_effect=OSError(err_code, "blocked")):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        promote_adapters._load_json_file(str(sample))

            st_real = real_lstat(sample)
            with patch.object(promote_adapters.os, "fstat", return_value=SimpleNamespace(
                st_mode=st_real.st_mode, st_dev=st_real.st_dev, st_ino=st_real.st_ino,
                st_size=st_real.st_size, st_mtime_ns=st_real.st_mtime_ns + 1)):
                with self.assertRaisesRegex(ValueError, "changed while opening"):
                    promote_adapters._load_json_file(str(sample))
            calls = []
            def fstat_flip(fd):
                st = real_fstat(fd)
                calls.append(1)
                if len(calls) == 1:
                    return st
                return SimpleNamespace(
                    st_mode=st.st_mode, st_dev=st.st_dev, st_ino=st.st_ino,
                    st_size=st.st_size, st_mtime_ns=st.st_mtime_ns + 1)
            with patch.object(promote_adapters.os, "fstat", side_effect=fstat_flip):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    promote_adapters._load_json_file(str(sample))

            if os.path.exists("/dev/zero"):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    promote_adapters._load_json_file("/dev/zero")

            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                fifo = root / "pipe.json"
                os.mkfifo(fifo)
                with self.assertRaisesRegex(ValueError, "regular file"):
                    promote_adapters._read_bounded_json_text(str(fifo))
                journal_fifo = models / promote_adapters.CLI_PUBLICATION_JOURNAL
                os.mkfifo(journal_fifo)
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        promote_adapters._recover_publication_locked()
                journal_fifo.unlink()

            if hasattr(os, "symlink"):
                outside = root / "outside.json"
                outside.write_text('{"passed": true, "median_ecapa": 0.9}', encoding="utf-8")
                linked = root / "linked.json"
                try:
                    linked.symlink_to(outside)
                except OSError:
                    pass
                else:
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        promote_adapters._load_json_file(str(linked))
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.assertIsNone(promote_adapters.get_gate_evidence(str(linked)))
                broken = root / "broken.json"
                try:
                    broken.symlink_to(root / "does_not_exist.json")
                except OSError:
                    pass
                else:
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertIsNone(promote_adapters.get_gate_evidence(str(broken)))
                    self.assertIn("regular file", err.getvalue())
                    broken_models = root / "broken_models"
                    broken_models.mkdir()
                    (broken_models / "manifest.json").symlink_to(root / "does_not_exist.json")
                    with patch.object(promote_adapters, "MODELS", str(broken_models)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)):
                        with self.assertRaisesRegex(ValueError, "regular file"):
                            promote_adapters.revert_manifest({"voice"}, "zero")

            # Deep secondary metadata (aliases, manifest via id map, campaign journal & siblings).
            (gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}), encoding="utf-8")
            (models / "manifest.json").write_text(
                json.dumps([{"id": "voice", "gate_ecapa": 0.7}]), encoding="utf-8")
            deep_aliases = '{"version": 1, "aliases": {}, "junk": ' + "[" * 1200 + "]" * 1200 + "}"
            (models / "adapter_id_aliases.json").write_text(deep_aliases, encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertIsNone(promote_adapters.shipped_scores())
            self.assertIn("nesting depth exceeds limit", err.getvalue())
            (models / "adapter_id_aliases.json").unlink()

            deep_manifest_dir = root / "deep_manifest_models"
            deep_manifest_dir.mkdir()
            (deep_manifest_dir / "manifest.json").write_text(
                '[{"id": "voice", "junk": ' + "[" * 1200 + "]" * 1200 + "}]", encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(deep_manifest_dir)):
                with self.assertRaisesRegex(ValueError, "nesting depth exceeds limit"):
                    promote_adapters.get_publication_adapter_names_locked(["voice"])

            deep_campaign = (
                '{"schema_version": 1, "campaign_id": "c", "status": "complete", '
                '"members": {"other": {"adapter": "a", "dataset": "d"}}, "junk": '
                + "[" * 1200 + "]" * 1200 + "}"
            )
            (gates / "regate_provenance_campaign.json").write_text(deep_campaign, encoding="utf-8")
            gate_file = gates / "gate_promote__voice.json"
            gate_file.write_text(
                json.dumps({"passed": True, "median_ecapa": 0.9, "generation_failures": 0}),
                encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))
            self.assertIn("nesting depth exceeds limit", err.getvalue())

            # Campaign sibling gate with depth 1200 is pre-validated before gate_campaign reads it.
            (gates / "regate_provenance_campaign.json").write_text(json.dumps({
                "schema_version": 1,
                "campaign_id": "c",
                "status": "complete",
                "members": {
                    "voice": {"adapter": "a", "dataset": "d"},
                    "sibling": {"adapter": "b", "dataset": "d"},
                },
            }), encoding="utf-8")
            (gates / "gate_promote__sibling.json").write_text(
                '{"passed": true, "junk": ' + "[" * 1200 + "]" * 1200 + "}", encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))
            self.assertIn("nesting depth exceeds limit", err.getvalue())
            (gates / "gate_promote__sibling.json").unlink()
            (gates / "regate_provenance_campaign.json").unlink()

            # promote() rejects gate and unseen shipped-gate bytes changed between validation and snapshot.
            write_test_adapter(models / "voice", value=1)
            write_test_adapter(source, value=2)
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                 patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                              return_value=({"passed": True, "median_ecapa": 0.9,
                                             "generation_failures": 0}, "f" * 64)), \
                 contextlib.redirect_stderr(io.StringIO()) as err, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(1, promote_adapters.promote(["voice"], "toctou", False))
            self.assertIn("changed during validation", err.getvalue())

            import hashlib as _hashlib
            clean_unseen = gates / "unseen_gate__voice__clean.json"
            shipped_unseen = gates / "unseen_gate__voice__shipped.json"
            clean_unseen.write_text(
                json.dumps({"passed": True, "median_ecapa": 0.9, "generation_failures": 0}),
                encoding="utf-8")
            shipped_unseen.write_text(
                json.dumps({"median_ecapa": 0.4, "generation_failures": 0}),
                encoding="utf-8")
            clean_sha = _hashlib.sha256(clean_unseen.read_bytes()).hexdigest()
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", promote_adapters.UNSEEN_PREFIX), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                 patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                              side_effect=[
                                  ({"passed": True, "median_ecapa": 0.9,
                                    "generation_failures": 0}, clean_sha),
                                  ({"median_ecapa": 0.4, "generation_failures": 0}, "e" * 64),
                              ]), \
                 contextlib.redirect_stderr(io.StringIO()) as err, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(1, promote_adapters.promote(["voice"], "toctou-unseen", False))
            self.assertIn("changed during validation", err.getvalue())

            # _recover_publication_locked rejects FIFO manifest.before without hanging.
            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                ws_fifo = models / ".promotion-snapfifo"
                for sub in ("originals", "failed", "staged"):
                    (ws_fifo / sub).mkdir(parents=True, exist_ok=True)
                os.mkfifo(ws_fifo / "manifest.before")
                journal_snap = models / promote_adapters.CLI_PUBLICATION_JOURNAL
                journal_snap.write_text(json.dumps({
                    "version": 1,
                    "operation": "promotion",
                    "status": "pending",
                    "stamp": "snapfifo",
                    "workspace": ".promotion-snapfifo",
                    "backup_root": os.path.realpath(str(backups)),
                    "names": ["voice"],
                    "manifest_present": True,
                    "manifest_sha256": "0" * 64,
                    "original_bundle_sha256": {"voice": "1" * 64},
                }), encoding="utf-8")
                with patch.object(promote_adapters, "MODELS", str(models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    with self.assertRaisesRegex(ValueError, "invalid publication manifest snapshot"):
                        promote_adapters._recover_publication_locked()
                journal_snap.unlink()
                (ws_fifo / "manifest.before").unlink()

            # revert_manifest preserves finite zero (0.0) shipped_ecapa from receipts.
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([
                {"id": "voice", "gate_ecapa": 0.88, "retrained_at": "zero"},
            ]), encoding="utf-8")
            (backups / "zero.json").write_text(json.dumps({
                "adapters": [{"adapter": "voice", "shipped_ecapa": 0.0}],
            }), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)):
                self.assertEqual(1, promote_adapters.revert_manifest({"voice"}, "zero"))
            reverted = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(0.0, reverted[0]["gate_ecapa"])

            # Scanner edge cases: unterminated string, trailing backslash, escaped quote/backslash.
            promote_adapters._check_json_nesting_depth('"' + "[" * 200)
            promote_adapters._check_json_nesting_depth('"' + "[" * 200 + "\\")
            promote_adapters._check_json_nesting_depth('{"a": "\\"' + "[" * 65 + '", "b": []}')
            promote_adapters._check_json_nesting_depth('{"a": "\\\\"' + ', "b": ' + "[" * 63 + "]" * 63 + "}")
            with self.assertRaises(ValueError):
                promote_adapters._check_json_nesting_depth('{"a": "\\\\"' + ', "b": ' + "[" * 64 + "]" * 64 + "}")
            with self.assertRaises(ValueError):
                promote_adapters._check_json_nesting_depth("}" * 100 + "[" * 65 + "]" * 65)

            # Verify O_BINARY flag (Windows), fstat non-regular swap, read truncation, and sibling duplicate keys.
            seen_win_flags = []
            def capture_win_open(path, flags, *args, **kwargs):
                seen_win_flags.append(flags)
                return real_os_open(path, flags & ~0x8000, *args, **kwargs)
            with patch.object(promote_adapters.os, "O_BINARY", 0x8000, create=True), \
                 patch.object(promote_adapters.os, "open", side_effect=capture_win_open):
                promote_adapters._load_json_file(str(sample))
            self.assertTrue(seen_win_flags[0] & 0x8000)

            with patch.object(promote_adapters.os, "fstat", return_value=SimpleNamespace(
                st_mode=_stat.S_IFIFO | 0o600, st_dev=st_real.st_dev, st_ino=st_real.st_ino,
                st_size=st_real.st_size, st_mtime_ns=st_real.st_mtime_ns)):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    promote_adapters._load_json_file(str(sample))

            # fstat size > max_bytes after lstat <= max_bytes must report size limit, not open race.
            with patch.object(promote_adapters, "MAX_JSON_BYTES", st_real.st_size), \
                 patch.object(promote_adapters.os, "fstat", return_value=SimpleNamespace(
                     st_mode=st_real.st_mode, st_dev=st_real.st_dev, st_ino=st_real.st_ino,
                     st_size=st_real.st_size + 100, st_mtime_ns=st_real.st_mtime_ns)):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    promote_adapters._load_json_file(str(sample))

            class _StreamOverride:
                def __init__(self, real_stream, payload):
                    self._real = real_stream
                    self._payload = payload
                    self._done = False
                def fileno(self):
                    return self._real.fileno()
                def read(self, _n=-1):
                    if self._done:
                        return b""
                    self._done = True
                    return self._payload
                def close(self):
                    self._real.close()
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    self.close()
            real_fdopen = os.fdopen
            with patch.object(promote_adapters.os, "fdopen",
                              side_effect=lambda fd, mode="rb": _StreamOverride(real_fdopen(fd, mode), b"{")):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    promote_adapters._load_json_file(str(sample))
            with patch.object(promote_adapters, "MAX_JSON_BYTES", st_real.st_size), \
                 patch.object(promote_adapters.os, "fdopen",
                              side_effect=lambda fd, mode="rb": _StreamOverride(
                                  real_fdopen(fd, mode), b" " * (st_real.st_size + 4))):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    promote_adapters._load_json_file(str(sample))

            # Direct _copy_regular_file checks: size limit during streaming, read race, mtime, and mode preservation.
            copy_dst = root / "copied_sample.json"
            if os.name == "posix":
                os.chmod(sample, 0o600)
            promote_adapters._copy_regular_file(str(sample), str(copy_dst), max_bytes=st_real.st_size)
            self.assertEqual(sample.read_bytes(), copy_dst.read_bytes())
            self.assertEqual(os.stat(sample).st_mtime_ns, os.stat(copy_dst).st_mtime_ns)
            self.assertEqual(_stat.S_IMODE(os.stat(sample).st_mode), _stat.S_IMODE(os.stat(copy_dst).st_mode))
            if os.name == "posix":
                self.assertEqual(0o600, _stat.S_IMODE(os.stat(copy_dst).st_mode))
            with patch.object(promote_adapters.os, "fdopen",
                              side_effect=lambda fd, mode="rb": _StreamOverride(real_fdopen(fd, mode), b"{")):
                with self.assertRaisesRegex(ValueError, "changed while reading"):
                    promote_adapters._copy_regular_file(str(sample), str(copy_dst))
            with patch.object(promote_adapters.os, "fdopen",
                              side_effect=lambda fd, mode="rb": _StreamOverride(
                                  real_fdopen(fd, mode), b" " * (st_real.st_size + 4))):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    promote_adapters._copy_regular_file(str(sample), str(copy_dst), max_bytes=st_real.st_size)

            (gates / "regate_provenance_campaign.json").write_text(json.dumps({
                "schema_version": 1, "campaign_id": "c", "status": "complete",
                "members": {"voice": {"adapter": "a", "dataset": "d"}, "sibling": {"adapter": "b", "dataset": "d"}},
            }), encoding="utf-8")
            (gates / "gate_promote__sibling.json").write_text(
                '{"passed": false, "passed": true}', encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertIsNone(promote_adapters.get_gate_evidence(str(gate_file)))
            self.assertIn("duplicate JSON object key", err.getvalue())
            (gates / "gate_promote__sibling.json").unlink()
            (gates / "regate_provenance_campaign.json").unlink()

            # Finding 1: rollback with adapter_id_aliases.json rejects oversized/FIFO/symlink manifest before swap.
            rb_root = root / "rb_guard"
            rb_models = rb_root / "models"
            rb_backups = rb_root / "backups"
            (rb_models / "voice").mkdir(parents=True)
            (rb_backups / "st" / "voice").mkdir(parents=True)
            write_test_adapter(rb_models / "voice", value=1)
            write_test_adapter(rb_backups / "st" / "voice", value=2)
            (rb_models / "adapter_id_aliases.json").write_text(
                json.dumps({"version": 1, "aliases": {}}), encoding="utf-8")
            live_before = (rb_models / "voice" / "adapter_model.safetensors").read_bytes()
            (rb_models / "manifest.json").write_text('[{"id": "voice"}]' + " " * 64, encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(rb_models)), \
                 patch.object(promote_adapters, "BACKUPS", str(rb_backups)), \
                 patch.object(promote_adapters, "MAX_JSON_BYTES", 32):
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    promote_adapters.rollback("st")
            self.assertEqual(live_before, (rb_models / "voice" / "adapter_model.safetensors").read_bytes())
            self.assertFalse((rb_models / promote_adapters.CLI_PUBLICATION_JOURNAL).exists())
            (rb_models / "manifest.json").unlink()
            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                os.mkfifo(rb_models / "manifest.json")
                with patch.object(promote_adapters, "MODELS", str(rb_models)), \
                     patch.object(promote_adapters, "BACKUPS", str(rb_backups)):
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        promote_adapters.rollback("st")
                (rb_models / "manifest.json").unlink()
            if hasattr(os, "symlink"):
                outside_m = rb_root / "outside_manifest.json"
                outside_m.write_text('[{"id": "voice"}]', encoding="utf-8")
                for target_m in (outside_m, rb_root / "missing_manifest.json"):
                    try:
                        (rb_models / "manifest.json").symlink_to(target_m)
                    except OSError:
                        break
                    with patch.object(promote_adapters, "MODELS", str(rb_models)), \
                         patch.object(promote_adapters, "BACKUPS", str(rb_backups)):
                        with self.assertRaisesRegex(ValueError, "regular file"):
                            promote_adapters.rollback("st")
                    self.assertTrue(os.path.islink(rb_models / "manifest.json"))
                    (rb_models / "manifest.json").unlink()

            # Finding 2: promote() rejects FIFO/symlink/broken-symlink/oversized JSON in source,
            # while allowing non-JSON binary assets larger than MAX_JSON_BYTES.
            pm_root = root / "pm_guard"
            pm_models, pm_source, pm_gates, pm_backups = (
                pm_root / n for n in ("models", "source", "gates", "backups")
            )
            (pm_models / "voice").mkdir(parents=True)
            pm_source.mkdir()
            pm_gates.mkdir()
            write_test_adapter(pm_models / "voice", value=1)
            write_test_adapter(pm_source, value=2)
            (pm_models / "manifest.json").write_text(json.dumps([{"id": "voice", "gate_ecapa": 0.4}]), encoding="utf-8")
            (pm_gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}), encoding="utf-8")
            (pm_gates / "gate_promote__voice.json").write_text(
                json.dumps({"passed": True, "median_ecapa": 0.9, "generation_failures": 0, "adapter": str(pm_source)}),
                encoding="utf-8")
            pm_manifest_before = (pm_models / "manifest.json").read_bytes()
            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                (pm_source / "training_meta.json").unlink(missing_ok=True)
                os.mkfifo(pm_source / "training_meta.json")
                with patch.object(promote_adapters, "MODELS", str(pm_models)), \
                     patch.object(promote_adapters, "GATES", str(pm_gates)), \
                     patch.object(promote_adapters, "BACKUPS", str(pm_backups)), \
                     patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                     patch.object(promote_adapters, "get_adapter_source", return_value=str(pm_source)), \
                     contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(1, promote_adapters.promote(["voice"], "fifo-meta", False))
                self.assertIn("regular file", out.getvalue())
                self.assertEqual(pm_manifest_before, (pm_models / "manifest.json").read_bytes())
                self.assertFalse(pm_backups.exists())
            if hasattr(os, "symlink"):
                outside_meta = pm_root / "outside_meta.json"
                outside_meta.write_text('{"num_samples": 777}', encoding="utf-8")
                for target_meta, st_name in ((outside_meta, "link-meta"), (pm_root / "missing_meta.json", "broken-meta")):
                    (pm_source / "training_meta.json").unlink(missing_ok=True)
                    try:
                        (pm_source / "training_meta.json").symlink_to(target_meta)
                    except OSError:
                        break
                    with patch.object(promote_adapters, "MODELS", str(pm_models)), \
                         patch.object(promote_adapters, "GATES", str(pm_gates)), \
                         patch.object(promote_adapters, "BACKUPS", str(pm_backups)), \
                         patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                         patch.object(promote_adapters, "get_adapter_source", return_value=str(pm_source)), \
                         contextlib.redirect_stdout(io.StringIO()) as out:
                        self.assertEqual(1, promote_adapters.promote(["voice"], st_name, False))
                    self.assertIn("regular file", out.getvalue())
                    self.assertEqual(pm_manifest_before, (pm_models / "manifest.json").read_bytes())
                    self.assertFalse(pm_backups.exists())

            (pm_source / "training_meta.json").unlink(missing_ok=True)
            (pm_source / "training_meta.json").write_text('{"num_samples": 5}' + " " * 1800, encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(pm_models)), \
                 patch.object(promote_adapters, "GATES", str(pm_gates)), \
                 patch.object(promote_adapters, "BACKUPS", str(pm_backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "MAX_JSON_BYTES", 1536), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(pm_source)), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(1, promote_adapters.promote(["voice"], "big-meta", False))
            self.assertIn("exceeds size limit", out.getvalue())
            self.assertEqual(pm_manifest_before, (pm_models / "manifest.json").read_bytes())
            self.assertFalse(pm_backups.exists())

            (pm_source / "training_meta.json").write_text('{"num_samples": 5}', encoding="utf-8")
            (pm_source / "ref_sample.wav").write_bytes(b"RIFF" + b"\x00" * 2048)
            with patch.object(promote_adapters, "MODELS", str(pm_models)), \
                 patch.object(promote_adapters, "GATES", str(pm_gates)), \
                 patch.object(promote_adapters, "BACKUPS", str(pm_backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "MAX_JSON_BYTES", 1536), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(pm_source)), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(0, promote_adapters.promote(["voice"], "big-wav", False))
            self.assertEqual(2052, (pm_models / "voice" / "ref_sample.wav").stat().st_size)

            # Low 5: gate appearing between _validate_gate_file_json (None) and snapshot must be refused.
            (pm_gates / "gate_promote__voice.json").unlink()
            passing_gate = {"passed": True, "median_ecapa": 0.95, "generation_failures": 0, "adapter": str(pm_source)}
            with patch.object(promote_adapters, "MODELS", str(pm_models)), \
                 patch.object(promote_adapters, "GATES", str(pm_gates)), \
                 patch.object(promote_adapters, "BACKUPS", str(pm_backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                              return_value=(passing_gate, "0" * 64)), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(1, promote_adapters.promote(["voice"], "race-gate", True))
            self.assertIn("gate evidence changed during validation", err.getvalue())

            unseen_clean = pm_gates / f"{promote_adapters.UNSEEN_PREFIX}voice__clean.json"
            unseen_clean.write_text(json.dumps(passing_gate), encoding="utf-8")
            unseen_clean_sha = hashlib.sha256(unseen_clean.read_bytes()).hexdigest()
            shipped_gate_obj = {"median_ecapa": 0.4, "generation_failures": 0}
            def fake_unseen_snapshot(gate_path):
                if gate_path.endswith("__clean.json"):
                    return passing_gate, unseen_clean_sha
                return shipped_gate_obj, "1" * 64
            with patch.object(promote_adapters, "MODELS", str(pm_models)), \
                 patch.object(promote_adapters, "GATES", str(pm_gates)), \
                 patch.object(promote_adapters, "BACKUPS", str(pm_backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", promote_adapters.UNSEEN_PREFIX), \
                 patch.object(promote_adapters, "get_campaign_gate_evidence_snapshot",
                              side_effect=fake_unseen_snapshot), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(1, promote_adapters.promote(["voice"], "race-shipped", True))
            self.assertIn("shipped gate evidence changed during validation", err.getvalue())

            # Finding 3: update_manifest() and revert_manifest() pre-validate adapter_id_aliases.json consistently.
            al_models = root / "al_models"
            al_models.mkdir()
            (al_models / "manifest.json").write_text(
                json.dumps([{"id": "voice", "gate_ecapa": 0.5, "retrained_at": "st"}]), encoding="utf-8")
            for bad_aliases in (
                '{"version": 1, "aliases": {}, "junk": ' + "[" * 1200 + "]" * 1200 + "}",
                '{"version": 1, "aliases": {}, "extra": NaN}',
                '{"version": 1, "version": 1, "aliases": {}}',
            ):
                (al_models / "adapter_id_aliases.json").write_text(bad_aliases, encoding="utf-8")
                with patch.object(promote_adapters, "MODELS", str(al_models)), \
                     patch.object(promote_adapters, "BACKUPS", str(backups)):
                    with self.assertRaises(ValueError):
                        promote_adapters.update_manifest({"voice": 0.8}, "s2", source_paths={})
                    with self.assertRaises(ValueError):
                        promote_adapters.revert_manifest({"voice"}, "st")

    def test_adapter_config_and_checkpoint_journal_boundary_wrappers(self):
        import ast
        import contextlib
        import io
        import shutil as _shutil

        # Structural AST guard: every external JSON-reading helper in promote_adapters.py
        # must be called only inside its dedicated boundary wrapper.
        tree = ast.parse(Path(promote_adapters.__file__).read_text(encoding="utf-8"))
        allowed_callers = {
            "validate_adapter_artifacts": {"_validate_adapter_artifacts"},
            "get_adapter_checkpoint_generation_recovery_command": {"_get_checkpoint_generation_recovery_command"},
            "get_adapter_id_map_locked": {"_get_adapter_id_map_locked"},
            "get_resolved_adapter_manifest_rows_locked": {"_load_manifest_entries_locked"},
            "get_campaign_gate_evidence": {"get_gate_evidence"},
            "get_campaign_gate_evidence_snapshot": {"promote"},
            "loads": {"_parse_json_bytes"},
            "load": set(),
            "copy2": set(),
        }
        found_callers = {name: set() for name in allowed_callers}
        for node in tree.body:
            scope = node.name if isinstance(node, ast.FunctionDef) else "<module>"
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    func = sub.func
                    callee = func.id if isinstance(func, ast.Name) else (
                        func.attr if isinstance(func, ast.Attribute) else None
                    )
                    if callee in found_callers:
                        found_callers[callee].add(scope)
        for callee, allowed in allowed_callers.items():
            self.assertTrue(
                found_callers[callee].issubset(allowed),
                f"{callee} called outside boundary wrapper: {found_callers[callee]}",
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            gates = root / "gates"
            source = root / "source"
            backups = root / "backups"
            gates.mkdir()
            write_test_adapter(models / "voice", value=1)
            write_test_adapter(source, value=2)
            (models / "manifest.json").write_text(
                json.dumps([{"id": "voice", "gate_ecapa": 0.4}]), encoding="utf-8")
            (gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps({"results": [{"adapter": "voice", "ecapa": 0.4}]}), encoding="utf-8")
            (gates / "gate_promote__voice.json").write_text(
                json.dumps({"passed": True, "median_ecapa": 0.9, "generation_failures": 0,
                            "adapter": str(source)}),
                encoding="utf-8")
            valid_cfg = (source / "adapter_config.json").read_text(encoding="utf-8")
            base_cfg = json.loads(valid_cfg)
            bad_configs = {
                "depth1200": json.dumps({**base_cfg})[:-1] + ', "junk": ' + "[" * 1200 + "]" * 1200 + "}",
                "depth65": json.dumps({**base_cfg})[:-1] + ', "junk": ' + "[" * 65 + "]" * 65 + "}",
                "dup_key": '{"peft_type": "LORA", "r": 2, "r": 8, "lora_alpha": 4}',
                "nan": '{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "lora_dropout": NaN}',
                "non_dict": "[]",
            }
            for kind, payload in bad_configs.items():
                with self.subTest(cfg_kind=kind):
                    (source / "adapter_config.json").write_text(payload, encoding="utf-8")
                    with patch.object(promote_adapters, "MODELS", str(models)), \
                         patch.object(promote_adapters, "GATES", str(gates)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)), \
                         patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                         patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                         contextlib.redirect_stdout(io.StringIO()), \
                         contextlib.redirect_stderr(io.StringIO()):
                        ok, _score, reason = promote_adapters.check("voice", {"voice": 0.4})
                        self.assertFalse(ok)
                        self.assertIn("adapter", reason)
                        self.assertEqual(1, promote_adapters.promote(["voice"], f"dry-{kind}", True))
                        self.assertEqual(1, promote_adapters.promote(["voice"], f"real-{kind}", False))
                    self.assertFalse(backups.exists())

            # Oversized adapter_config.json must fail in check() and --dry-run before reading unboundedly.
            (source / "adapter_config.json").write_text(valid_cfg + " " * 2048, encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                 patch.object(promote_adapters, "MAX_JSON_BYTES", 1536), \
                 patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                ok, _score, reason = promote_adapters.check("voice", {"voice": 0.4})
                self.assertFalse(ok)
                self.assertIn("size limit", reason)
                self.assertEqual(1, promote_adapters.promote(["voice"], "dry-big-cfg", True))

            # Symlink adapter_config.json must fail in check() and --dry-run, not only live staging.
            if hasattr(os, "symlink"):
                ext_cfg = root / "ext_adapter_config.json"
                ext_cfg.write_text(valid_cfg, encoding="utf-8")
                (source / "adapter_config.json").unlink()
                try:
                    (source / "adapter_config.json").symlink_to(ext_cfg)
                except OSError:
                    (source / "adapter_config.json").write_text(valid_cfg, encoding="utf-8")
                else:
                    with patch.object(promote_adapters, "MODELS", str(models)), \
                         patch.object(promote_adapters, "GATES", str(gates)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)), \
                         patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                         patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                         contextlib.redirect_stdout(io.StringIO()), \
                         contextlib.redirect_stderr(io.StringIO()):
                        ok, _score, reason = promote_adapters.check("voice", {"voice": 0.4})
                        self.assertFalse(ok)
                        self.assertIn("regular file", reason)
                        self.assertEqual(1, promote_adapters.promote(["voice"], "dry-link-cfg", True))
                    (source / "adapter_config.json").unlink()
                    (source / "adapter_config.json").write_text(valid_cfg, encoding="utf-8")

            # Non-dict adapter_config.json fails before delegating to validate_adapter_artifacts.
            (source / "adapter_config.json").write_text("[]", encoding="utf-8")
            with patch.object(promote_adapters, "validate_adapter_artifacts",
                              side_effect=AssertionError("must fail before validate_adapter_artifacts")):
                with self.assertRaisesRegex(promote_adapters.AdapterValidationError, "JSON object"):
                    promote_adapters._validate_adapter_artifacts(str(source))
            (source / "adapter_config.json").write_text(valid_cfg, encoding="utf-8")

            # Simulated RecursionError inside validate_adapter_artifacts converts to AdapterValidationError,
            # while AdapterValidationDependencyError propagates unchanged.
            with patch.object(promote_adapters, "validate_adapter_artifacts",
                              side_effect=RecursionError("simulated")):
                with self.assertRaisesRegex(promote_adapters.AdapterValidationError, "adapter"):
                    promote_adapters._validate_adapter_artifacts(str(source))
            from adapter_artifacts import AdapterValidationDependencyError
            with patch.object(promote_adapters, "validate_adapter_artifacts",
                              side_effect=AdapterValidationDependencyError("missing peft")):
                with self.assertRaises(AdapterValidationDependencyError):
                    promote_adapters._validate_adapter_artifacts(str(source))

            # Non-JSON PROMOTE_FILES staging errors say "adapter file", not "JSON file".
            if hasattr(os, "symlink"):
                ext_wav = root / "ext.wav"
                ext_wav.write_bytes(b"RIFF" + b"\x00" * 32)
                try:
                    (source / "ref_sample.wav").symlink_to(ext_wav)
                except OSError:
                    pass
                else:
                    with patch.object(promote_adapters, "MODELS", str(models)), \
                         patch.object(promote_adapters, "GATES", str(gates)), \
                         patch.object(promote_adapters, "BACKUPS", str(backups)), \
                         patch.object(promote_adapters, "GATE_PREFIX", "gate_promote__"), \
                         patch.object(promote_adapters, "get_adapter_source", return_value=str(source)), \
                         contextlib.redirect_stdout(io.StringIO()) as out:
                        self.assertEqual(1, promote_adapters.promote(["voice"], "wav-link", False))
                    self.assertIn("adapter file must be a regular file", out.getvalue())
                    (source / "ref_sample.wav").unlink()

            # Checkpoint generation journals: FIFO, depth 1200, depth 65, oversized, dup-key, NaN
            # must raise ValueError immediately without hanging or leaking RecursionError.
            from adapter_publication import get_adapter_checkpoint_generation_journal
            ckpt_models = root / "ckpt_models"
            ckpt_models.mkdir()
            marker = get_adapter_checkpoint_generation_journal(ckpt_models / "voice")
            for label, payload in (
                ("depth1200", '{"adapter": "voice", "x": ' + "[" * 1200 + "]" * 1200 + "}"),
                ("depth65", '{"adapter": "voice", "x": ' + "[" * 65 + "]" * 65 + "}"),
                ("dup", '{"adapter": "voice", "adapter": "voice"}'),
                ("nan", '{"adapter": "voice", "x": NaN}'),
                ("oversized", '{"adapter": "voice"}' + " " * 128),
            ):
                with self.subTest(ckpt_kind=label):
                    marker.write_text(payload, encoding="utf-8")
                    cap = 64 if label == "oversized" else promote_adapters.MAX_JSON_BYTES
                    with patch.object(promote_adapters, "MODELS", str(ckpt_models)), \
                         patch.object(promote_adapters, "MAX_JSON_BYTES", cap):
                        for action in (
                            lambda: promote_adapters.promote(["voice"], "st", True),
                            lambda: promote_adapters.rollback("st"),
                            promote_adapters.recover_publication,
                        ):
                            with self.assertRaisesRegex(ValueError, "inspect retained checkpoint generation journal") as ctx:
                                action()
                            self.assertIn(marker.name, str(ctx.exception))
                            self.assertNotIn(str(ckpt_models), str(ctx.exception))
            marker.unlink()

            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                os.mkfifo(marker)
                with patch.object(promote_adapters, "MODELS", str(ckpt_models)):
                    for action in (
                        lambda: promote_adapters.promote(["voice"], "st", True),
                        lambda: promote_adapters.rollback("st"),
                        promote_adapters.recover_publication,
                    ):
                        with self.assertRaisesRegex(ValueError, "inspect retained checkpoint generation journal") as ctx:
                            action()
                        self.assertIn(marker.name, str(ctx.exception))
                        self.assertNotIn(str(ckpt_models), str(ctx.exception))
                marker.unlink()

            with patch.object(promote_adapters, "MODELS", str(ckpt_models)), \
                 patch.object(promote_adapters, "get_adapter_checkpoint_generation_recovery_command",
                              side_effect=RecursionError("simulated")):
                with self.assertRaisesRegex(ValueError, "inspect retained checkpoint generation journal") as ctx:
                    promote_adapters.recover_publication()
                self.assertNotIn(str(ckpt_models), str(ctx.exception))

            # Valid checkpoint journal preserves the exact --recover-output command.
            marker.write_text(json.dumps({"adapter": "voice"}), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(ckpt_models)):
                with self.assertRaisesRegex(ValueError, "adapter_checkpoint_transaction.py --recover-output"):
                    promote_adapters.recover_publication()
            marker.unlink()
            _shutil.rmtree(ckpt_models)


if __name__ == "__main__":
    unittest.main()
