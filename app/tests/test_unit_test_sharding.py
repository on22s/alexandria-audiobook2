"""Unit-test sharding must run every test exactly once; a dropped test cannot hide."""
import importlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import check_shard_reports as checker
import time_unit_suite
import unit_test_sharding as sharding
import verify_release
from tests import hypothesis_profile  # noqa: F401 - installs the bounded CI profile

APP = Path(__file__).resolve().parent.parent
INVENTORY = json.loads((APP / "tests" / "unit_test_inventory.json").read_text(encoding="utf-8"))
MODULES = sorted(INVENTORY)


def fake_test(identifier):
    class Fake(unittest.TestCase):
        def runTest(self):
            pass

        def id(self):
            return identifier
    return Fake()


class ShardSpecTests(unittest.TestCase):
    def test_valid_specs(self):
        self.assertEqual((2, 3), sharding.parse_shard_spec("2/3"))
        self.assertEqual((1, 1), sharding.parse_shard_spec(" 1/1 "))

    def test_invalid_specs_are_refused(self):
        for spec in ("0/3", "4/3", "a/b", "1/0", "2", "1/3/5", "", None, 3, "-1/3"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                sharding.parse_shard_spec(spec)


class AssignmentTests(unittest.TestCase):
    durations = sharding.get_module_durations()

    def test_inner_workers_split_only_their_outer_shard_without_a_second_head_start(self):
        outer = sharding.get_test_shards(MODULES, self.durations, 8)
        identities = []
        census = []
        for number, modules in outer.items():
            workers = sharding.get_worker_shards(MODULES, self.durations, (number, 8), 4)
            self.assertEqual(sharding.get_test_shards(modules, self.durations, 4, head_start={}), workers)
            self.assertTrue(all(workers.values()))
            self.assertCountEqual(modules, [m for group in workers.values() for m in group])
            identities.extend(t for group in workers.values() for m in group for t in INVENTORY[m])
            unpinned = sharding.get_worker_shards(MODULES, self.durations, (number, 8), 4, census=True)
            census.extend(m for group in unpinned.values() for m in group)
        self.assertCountEqual(identities, [t for ids in INVENTORY.values() for t in ids])
        self.assertEqual(len(set(identities)), len(identities))
        self.assertCountEqual(census, set(MODULES) - sharding.FULL_CHECKOUT_MODULES)

    def test_full_checkout_census_stays_on_shard_one(self):
        # The 53 modules verified by the original two-arm census, including
        # readers that returned success after silently checking fewer files.
        verified = set("""
            test_added_commit_determinism test_alias_correction_rescore test_archived_corpus_failures
            test_artifact_provenance_integrity test_chain_artifact_scope test_chain_exit_codes
            test_chain_failure_guards test_chain_skip_guards test_chain_stage_commit_failures
            test_chain_stage_lib test_constraint_refine test_derived_file_hooks
            test_derived_prose_staging test_dropdown_layers test_exit_code_is_not_destroyed
            test_experiment_provenance test_goals_evidence_paths test_gpu_owner_death
            test_gpu_queue_owner test_index_added_commit_lag test_inventory
            test_legacy_attribution_audit test_morning_chain test_no_machine_paths
            test_pair_pdnc_pilots test_pc98_theme_css test_pipeline_repeat_scoring
            test_pixel_art test_pixel_art_mascot_visibility test_preparer_restart_lock
            test_promote_adapters test_published_anchors test_reanchor_provenance
            test_regate_campaign_chain test_replay_artifact test_resolve_generated
            test_runtime_ab_tools test_scene_context_listening test_score_anchor
            test_second_english_selection test_source_encoding_audit test_stage3_harnesses
            test_table_themes test_thunder_fold_swap test_tight_selection
            test_tracked_source_text_gate test_ui_contract test_ui_followups_rendered
            test_ui_themes_contrast test_vale_ui_copy test_vale_unslop
            test_voice_disclosure_state test_windows_import_boundary
        """.split())
        self.assertEqual(53, len(verified))
        self.assertLessEqual(verified, sharding.FULL_CHECKOUT_MODULES)
        self.assertLessEqual(sharding.FULL_CHECKOUT_MODULES, set(MODULES))
        outer = sharding.get_test_shards(MODULES, self.durations, 8)
        self.assertLessEqual(sharding.FULL_CHECKOUT_MODULES, set(outer[1]))

    def test_pins_apply_to_the_hosted_shard_count_only(self):
        # Only the hosted matrix gives shard 1 a full checkout. Another count splits by weight.
        pins = sorted(sharding.FULL_CHECKOUT_MODULES)
        self.assertEqual(pins, sharding.get_test_shards(pins, {}, sharding.CI_SHARDS)[1])
        for count in (2, 7, 9):
            with self.subTest(count=count):
                self.assertNotEqual(pins, sharding.get_test_shards(pins, {}, count)[1])

    def test_reserve_the_pinned_weight_only_in_the_outer_split(self):
        pin = "test_gpu_queue_owner"
        weights = {f"test_heavy_{i}": 200 for i in range(7)}
        weights.update({pin: 110, "test_next": 190})
        # The pin and the 108 seconds of checks already outweigh each heavy module.
        self.assertEqual([pin], sharding.get_test_shards(weights, weights, 8)[1])
        # An eight-worker split inside a shard has no such reservation.
        workers = sharding.get_worker_shards(weights, weights, (1, 1), 8)
        self.assertEqual([pin, "test_next"], workers[8])

    def test_eight_reports_match_the_inventory_and_keep_all_module_timings(self):
        expected = [test for ids in INVENTORY.values() for test in ids]
        reports = []
        with tempfile.TemporaryDirectory() as tmp:
            for number, group in sharding.get_test_shards(MODULES, self.durations, 8).items():
                ids = [test for name in group for test in INVENTORY[name]]
                result = dict(tests_ran=len(ids), test_ids=ids,
                              module_duration_seconds=dict.fromkeys(group, 1.0))
                gate = dict(name="unit_tests", status="passed", result=result)
                report = dict(shard=f"{number}/8", status="passed", gates=[gate])
                reports.append(report)
                directory = Path(tmp) / str(number)
                directory.mkdir()
                (directory / "release-report.json").write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual([], checker.get_shard_report_errors(reports, 8, len(expected), expected))
            self.assertEqual(dict.fromkeys(MODULES, 1.0), time_unit_suite.get_report_weights(tmp))
        # Keep the total right while duplicating one ID across shards.
        checker.get_unit_gate(reports[7])["result"]["test_ids"][0] = checker.get_unit_gate(
            reports[0])["result"]["test_ids"][0]
        errors = checker.get_shard_report_errors(reports, 8, len(expected), expected)
        self.assertTrue(any("more than once" in error for error in errors))
        self.assertTrue(any("not executed" in error for error in errors))

    @given(st.dictionaries(st.sampled_from(["test_gpu_queue_owner", "test_legacy_attribution_audit",
                                            "test_new", "test_other"]), st.integers(0, 10000)))
    @example({"test_gpu_queue_owner": 0, "test_legacy_attribution_audit": 9999, "test_new": 12})
    def test_weight_changes_cannot_move_full_checkout_tests(self, weights):
        shards = sharding.get_test_shards(weights, weights, 8)
        self.assertLessEqual(set(weights) & sharding.FULL_CHECKOUT_MODULES, set(shards[1]))
        self.assertCountEqual(list(weights), [m for group in shards.values() for m in group])

    def test_real_modules_are_covered_exactly_once_for_every_shard_count(self):
        for count in (1, 2, 3, 4, 7, 8, 20):
            with self.subTest(count=count):
                shards = sharding.get_test_shards(MODULES, self.durations, count)
                self.assertEqual(list(range(1, count + 1)), sorted(shards))
                flat = [name for modules in shards.values() for name in modules]
                self.assertEqual(MODULES, sorted(flat))          # complete
                self.assertEqual(len(flat), len(set(flat)))      # disjoint

    def test_result_does_not_depend_on_input_order(self):
        expected = sharding.get_test_shards(MODULES, self.durations, 3)
        shuffled = list(MODULES)
        random.Random(7).shuffle(shuffled)
        self.assertEqual(expected, sharding.get_test_shards(shuffled, self.durations, 3))

    def test_one_shard_is_everything(self):
        self.assertEqual({1: MODULES}, sharding.get_test_shards(MODULES, self.durations, 1))

    def test_shards_are_balanced_within_the_greedy_bound(self):
        weight = lambda name: self.durations.get(name, sharding.DEFAULT_WEIGHT_SECONDS)
        for count in (2, 3, 4):
            for head_start in ({}, sharding.SHARD_HEAD_START_SECONDS):
                with self.subTest(count=count, head_start=head_start):
                    shards = sharding.get_test_shards(MODULES, self.durations, count, head_start=head_start)
                    totals = [head_start.get(number, 0.0) + sum(weight(n) for n in modules)
                              for number, modules in shards.items()]
                    average = sum(totals) / count
                    # Longest-processing-time-first never exceeds the average by more than the largest item.
                    self.assertLessEqual(max(totals), average + max(weight(n) for n in MODULES) + 1e-9)

    def get_ci_shard_seconds(self, assignment_weights):
        """Recorded seconds per CI shard, head start included, when assigned by other weights."""
        shards = sharding.get_test_shards(MODULES, assignment_weights, 8)
        return [sharding.SHARD_HEAD_START_SECONDS.get(number, 0.0)
                + sum(self.durations.get(name, sharding.DEFAULT_WEIGHT_SECONDS) for name in modules)
                for number, modules in shards.items()]

    def test_recorded_times_keep_the_eight_ci_shards_even_and_losing_slow_ones_does_not(self):
        recorded = self.get_ci_shard_seconds(self.durations)
        self.assertLess(max(recorded) - min(recorded), 5)
        # Issue 4043: a slow module without a recorded time counts as one second,
        # so the shard that gets it runs over by the rest.
        slowest = sorted(self.durations, key=lambda name: (-self.durations[name], name))[:24]
        partial = {name: seconds for name, seconds in self.durations.items() if name not in slowest}
        unrecorded = self.get_ci_shard_seconds(partial)
        self.assertGreater(max(unrecorded) - min(unrecorded), 60)

    def test_the_four_workers_of_every_ci_shard_are_even(self):
        weight = lambda name: self.durations.get(name, sharding.DEFAULT_WEIGHT_SECONDS)
        for number in range(1, 9):
            with self.subTest(shard=number):
                workers = sharding.get_worker_shards(MODULES, self.durations, (number, 8), 4)
                totals = [sum(weight(name) for name in modules) for modules in workers.values()]
                self.assertLess(max(totals) - min(totals), 5)

    def test_known_slow_modules_have_a_recorded_time(self):
        # The first four are named in issue 4043. The rest took over 5 s in CI with no weight.
        # A renamed or deleted module drops out, so this never blocks an unrelated change.
        slow = {"test_librosa_cache_preparation", "test_issue_3454_3455_step1_plan_pins",
                "test_issue_3645_recovery_routes", "test_take_code_identity",
                "test_api_fuzz_changed_files", "test_damaged_voice_cards", "test_startup_lazy_imports"}
        for name in sorted(slow & set(MODULES)):
            with self.subTest(module=name):
                self.assertGreater(self.durations.get(name, 0), sharding.DEFAULT_WEIGHT_SECONDS)

    def test_checked_in_weights_name_test_modules_and_keep_the_floor(self):
        for name, seconds in self.durations.items():
            with self.subTest(module=name):
                self.assertRegex(name, r"\Atest_\w+\Z")
                self.assertGreaterEqual(seconds, 0.1)

    def test_shard_one_gets_less_unit_work_because_it_also_runs_the_other_gates(self):
        weight = lambda name: self.durations.get(name, sharding.DEFAULT_WEIGHT_SECONDS)
        units = lambda shards: [sum(weight(n) for n in modules) for modules in shards.values()]
        even = units(sharding.get_test_shards(MODULES, self.durations, 3, head_start={}))
        favoured = sharding.get_test_shards(MODULES, self.durations, 3)
        biased = units(favoured)
        # The allowance is measured and can change; pin its effect, not the
        # obsolete 100-second gap from the former 165-second allowance.
        self.assertLess(biased[0], min(biased[1:]) -
                        sharding.SHARD_HEAD_START_SECONDS[1] / 2)
        self.assertLess(max(even) - min(even), 20)                  # and without a head start they are even
        self.assertEqual(MODULES, sorted(n for modules in favoured.values() for n in modules))  # still complete

    def test_head_start_never_loses_a_module(self):
        for head_start in ({1: 1e9}, {1: 0.0, 2: 500.0}, {3: 40.0}, {}):
            with self.subTest(head_start=head_start):
                shards = sharding.get_test_shards(MODULES, self.durations, 3, head_start=head_start)
                flat = [n for modules in shards.values() for n in modules]
                self.assertEqual(MODULES, sorted(flat))
                self.assertEqual(len(flat), len(set(flat)))

    def test_a_module_with_no_recorded_time_is_still_assigned_once(self):
        names = MODULES + ["test_brand_new_module_without_a_weight"]
        shards = sharding.get_test_shards(names, self.durations, 3)
        holders = [number for number, modules in shards.items() if "test_brand_new_module_without_a_weight" in modules]
        self.assertEqual(1, len(holders))

    def test_near_instant_modules_get_a_floor_weight_and_spread_across_shards(self):
        times = {f"tests.test_tiny_{n:02}.Case.test_it": 0.004 for n in range(12)}
        times.update({"tests.test_slow.Case.test_a": 2.0, "tests.test_slow.Case.test_b": 1.14})
        weights = time_unit_suite.get_module_seconds(times)
        self.assertEqual(3.1, weights["test_slow"])
        self.assertEqual({0.1}, {weights[f"test_tiny_{n:02}"] for n in range(12)})
        tiny = sorted(name for name in weights if name.startswith("test_tiny_"))
        shards = sharding.get_test_shards(tiny, weights, 3, head_start={})
        self.assertEqual([4, 4, 4], [len(shards[number]) for number in (1, 2, 3)])

    def test_bad_inputs_are_refused(self):
        with self.assertRaises(ValueError):
            sharding.get_test_shards(["a", "a"], {}, 2)
        for count in (0, -1, True, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                sharding.get_test_shards(["a"], {}, count)

    def test_duration_file_rejects_non_numbers_negatives_and_nan(self):
        for bad in ('{"a": -1}', '{"a": "3"}', '{"a": true}', '[1]', '{"a": NaN}'):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "d.json"
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    sharding.get_module_durations(path)
        self.assertTrue(all(math.isfinite(v) and v >= 0 for v in self.durations.values()))


class SuiteFilteringTests(unittest.TestCase):
    def build(self):
        ids = [f"tests.test_{m}.Case.test_{n}" for m in "abcde" for n in (1, 2, 3)]
        return ids, unittest.TestSuite([unittest.TestSuite([fake_test(i) for i in ids[:7]]),
                                        unittest.TestSuite([fake_test(i) for i in ids[7:]])])

    def test_every_test_lands_in_exactly_one_shard_in_original_order(self):
        ids, suite = self.build()
        durations = {"test_a": 9, "test_b": 5, "test_c": 4, "test_d": 3, "test_e": 1}
        seen = []
        for index in (1, 2, 3):
            part = [t.id() for t in sharding.get_leaf_tests(sharding.get_sharded_suite(suite, index, 3, durations))]
            self.assertEqual(part, [i for i in ids if i in set(part)])   # order preserved
            seen += part
        self.assertEqual(sorted(ids), sorted(seen))

    def test_a_module_is_never_split_across_shards(self):
        ids, suite = self.build()
        owners = {}
        for index in (1, 2):
            for test in sharding.get_leaf_tests(sharding.get_sharded_suite(suite, index, 2, {})):
                owners.setdefault(sharding.get_test_module_key(test), set()).add(index)
        self.assertTrue(all(len(shards) == 1 for shards in owners.values()), owners)

    def test_a_module_that_fails_to_import_is_kept_not_dropped(self):
        broken = unittest.defaultTestLoader.loadTestsFromName("tests.test_zz_does_not_exist_for_sharding")
        failed = next(sharding.get_leaf_tests(broken))
        self.assertEqual("test_zz_does_not_exist_for_sharding", sharding.get_test_module_key(failed))
        suite = unittest.TestSuite([failed, fake_test("tests.test_ok.Case.test_1")])
        kept = [sharding.get_sharded_suite(suite, i, 2, {}) for i in (1, 2)]
        self.assertEqual(2, sum(len(list(sharding.get_leaf_tests(s))) for s in kept))
        self.assertEqual(1, sum(failed in set(sharding.get_leaf_tests(s)) for s in kept))


class CiEnvCommandLineTests(unittest.TestCase):
    def test_worker_requires_a_shard_and_a_valid_worker_number(self):
        receipt = self.root / "worker.json"
        valid = self.run_ci_env("--shard", "2/2", "--worker", "1/2", "--test-report", str(receipt))
        self.assertEqual(0, valid.returncode, valid.stderr)
        self.assertEqual(1, self.ran(valid))
        self.assertEqual("1/2", json.loads(receipt.read_text())["worker"])
        for options in (("--worker", "1/2"), ("--shard", "1/2", "--worker=0/2"),
                        ("--shard", "1/2", "--worker", "3/2"), ("--shard", "1/2", "--worker")):
            with self.subTest(options=options):
                self.assertNotEqual(0, self.run_ci_env(*options).returncode)

    def test_receipt_records_only_executed_shard_tests(self):
        unsharded = self.root / "all.json"
        result = self.run_ci_env("--test-report", str(unsharded))
        self.assertEqual(0, result.returncode, result.stderr)
        all_ids = json.loads(unsharded.read_text())["test_ids"]
        executed = []
        for index in (1, 2):
            receipt = self.root / f"shard-{index}.json"
            result = self.run_ci_env("--shard", f"{index}/2", "--test-report", str(receipt))
            self.assertEqual(0, result.returncode, result.stderr)
            ids = json.loads(receipt.read_text())["test_ids"]
            self.assertEqual(self.ran(result), len(ids))
            self.assertEqual(2, len(ids))
            executed.extend(ids)
        self.assertEqual(sorted(all_ids), sorted(executed))
        self.assertEqual(4, len(set(executed)))

    """The real `python -m ci_env discover ... --shard I/N` on throwaway test modules."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in "abcd":
            (self.root / f"test_shardfixture_{name}.py").write_text(
                "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n")

    def run_ci_env(self, *extra, head_start=False):
        arguments = ["discover", "-s", str(self.root), "-p", "test_shardfixture_*.py", "-v", *extra]
        if head_start:
            command = [sys.executable, "-m", "ci_env", *arguments]
        else:
            # Four 1-second fixture modules next to shard 1's real head start would all go to
            # the other shard; clear it so these tests check the partitioning mechanics.
            command = [sys.executable, "-c",
                       "import sys, unit_test_sharding as u; u.SHARD_HEAD_START_SECONDS.clear(); "
                       "import ci_env; sys.exit(ci_env.main(sys.argv[1:]))", *arguments]
        return subprocess.run(command, cwd=APP, capture_output=True, text=True, timeout=120)

    @staticmethod
    def ran(result):
        match = re.search(r"^Ran (\d+) tests? in ", result.stderr, re.M)
        return int(match.group(1)) if match else None

    def test_shards_partition_the_run_and_unsharded_runs_everything(self):
        self.assertEqual(4, self.ran(self.run_ci_env()))
        counts = [self.ran(self.run_ci_env("--shard", f"{i}/2")) for i in (1, 2)]
        self.assertEqual([2, 2], counts)

    def test_with_the_real_head_start_the_shards_still_cover_every_test_once(self):
        counts = []
        for index in (1, 2):
            receipt = self.root / f"shard-{index}.json"
            result = self.run_ci_env("--shard", f"{index}/2", "--test-report", str(receipt), head_start=True)
            counts.append(self.ran(result))
            payload = json.loads(receipt.read_text())
            expected_modules = {identifier.split(".")[0] for identifier in payload["test_ids"]}
            self.assertEqual(expected_modules, set(payload["module_duration_seconds"]))
        self.assertEqual(4, sum(counts))
        self.assertLess(counts[0], counts[1])        # shard 1 carries the other gates, so gets less

    def test_module_seconds_sum_test_intervals_even_when_output_is_buffered(self):
        receipt = self.root / "timings.json"
        partial = self.root / "running.json"
        for name, seconds in (("fast", 0.0004), ("slow", 3)):
            (self.root / f"test_timing_{name}.py").write_text(
                "import unittest\nfrom pathlib import Path\nfrom __main__ import clock\n"
                "def setUpModule(): clock.now += 90\n"
                "class T(unittest.TestCase):\n"
                f"    def test_one(self): clock.now += {seconds}\n"
                "    def test_two(self):\n"
                f"        clock.now += {seconds}\n"
                f"        Path({str(partial)!r}).write_bytes(Path({str(receipt)!r}).read_bytes())\n")
        script = (
            "import ci_env, contextlib, io, sys\nfrom types import SimpleNamespace\n"
            "clock = SimpleNamespace(now=0.0)\n"
            "ci_env.time = SimpleNamespace(monotonic=lambda: clock.now)\n"
            "with contextlib.redirect_stderr(io.StringIO()) as buffered:\n"
            "    code = ci_env.main(sys.argv[1:])\n"
            "sys.stderr.write(buffered.getvalue())\nsys.exit(code)\n")
        result = subprocess.run(
            [sys.executable, "-c", script, "discover", "-s", str(self.root), "-p", "test_timing_*.py",
             "-v", "--shard", "2/2", "--test-report", str(receipt)],
            cwd=APP, capture_output=True, text=True, timeout=120)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(4, self.ran(result))
        payload = json.loads(receipt.read_text())
        self.assertEqual({"test_timing_fast": 0.001, "test_timing_slow": 6},
                         payload["module_duration_seconds"])
        self.assertEqual(186.001, payload["duration_seconds"])
        running = json.loads(partial.read_text())
        self.assertFalse(running["complete"])
        self.assertEqual({"test_timing_fast": 0.001}, running["module_duration_seconds"])

    def test_equals_form_works_and_bad_specs_exit_nonzero_with_a_message(self):
        self.assertEqual(2, self.ran(self.run_ci_env("--shard=1/2")))
        for spec in ("3/2", "x", "0/1"):
            with self.subTest(spec=spec):
                result = self.run_ci_env("--shard", spec)
                self.assertNotEqual(0, result.returncode)
                self.assertIn("Shard", result.stderr + result.stdout)
        self.assertNotEqual(0, self.run_ci_env("--shard").returncode)

    def test_a_broken_test_file_fails_exactly_one_shard(self):
        (self.root / "test_shardfixture_broken.py").write_text("def oops(:\n")
        codes = []
        for index in (1, 2):
            receipt = self.root / f"shard-{index}.json"
            result = self.run_ci_env("--shard", f"{index}/2", "--test-report", str(receipt))
            codes.append(result.returncode)
            payload = json.loads(receipt.read_text())
            if result.returncode:
                self.assertEqual("failed", payload["status"])
                self.assertIn("test_shardfixture_broken", payload["module_duration_seconds"])
        self.assertEqual([0, 1], sorted(codes))

    def test_the_runner_turns_off_onnx_runtime_telemetry_before_a_test_module_loads(self):
        # ONNX Runtime reads the variable once, when the first module imports it. Its
        # uploader opens sockets a few seconds later, inside tests that count descriptors.
        (self.root / "test_telemetry_probe.py").write_text(
            "import os, subprocess, sys, unittest\n"
            "AT_IMPORT = os.environ.get('ORT_DISABLE_TELEMETRY')\n"
            "class T(unittest.TestCase):\n"
            "    def test_value(self):\n"
            "        code = \"import os; print(os.environ.get('ORT_DISABLE_TELEMETRY'))\"\n"
            "        child = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)\n"
            "        self.assertEqual(('1', '1'), (AT_IMPORT, child.stdout.strip()))\n")
        for inherited in (None, "0"):
            environment = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}
            if inherited is not None:
                environment["ORT_DISABLE_TELEMETRY"] = inherited
            with self.subTest(inherited=inherited):
                result = subprocess.run(
                    [sys.executable, "-m", "ci_env", "discover", "-s", str(self.root), "-p", "test_telemetry_probe.py", "-v"],
                    cwd=APP, env=environment, capture_output=True, text=True, timeout=120)
                self.assertEqual((0, 1), (result.returncode, self.ran(result)), result.stderr)

    def test_the_import_pass_skips_each_pinned_module_and_imports_the_rest_in_order(self):
        import ci_env
        imported, checked = [], []
        with patch.object(importlib, "import_module", side_effect=imported.append):
            ci_env.import_unpinned_test_modules(checked.append)
        names = sorted(path.name for path in (APP / "tests").glob("test_*.py"))
        expected = [name[:-3] for name in names if name[:-3] not in sharding.FULL_CHECKOUT_MODULES]
        self.assertEqual(["tests." + name for name in expected], imported)
        self.assertEqual(expected, checked)
        # Unpinned modules sort after the first pinned one. The pass must not stop there.
        self.assertGreater(len(names) - len(expected), 0)
        self.assertGreater(expected[-1], min(sharding.FULL_CHECKOUT_MODULES))


class VerifierShardTests(unittest.TestCase):
    def test_parallel_ci_uses_the_shard_deadline_and_publishes_the_serial_schema(self):
        result = {"tests_ran": 1, "test_ids": ["tests.test_a.A.test_it"],
                  "module_duration_seconds": {"test_a": 0.125}}
        with patch.object(verify_release, "run_ci_workers", return_value=result) as run:
            code, names, commands, report = self.run_main("--shard", "2/6", "--workers", "2")
            run.assert_called_once_with(APP, (2, 6), 2, verify_release.CI_UNIT_SHARD_TIMEOUT_SECONDS, clean_ci=False)
        self.assertEqual((0, ["unit_tests"], [], "2/6"), (code, names, commands, report["shard"]))
        self.assertEqual(result, checker.get_unit_gate(report)["result"])
        self.assertEqual(0, self.run_main("--shard", "2/6", "--workers", "1")[0])
        # The hosted unit job asks for clean worker checkouts. That request must reach the workers.
        with patch.object(verify_release, "run_ci_workers", return_value=result) as run:
            self.assertEqual(0, self.run_main("--shard", "2/8", "--workers", "4", "--clean-ci-workers")[0])
            run.assert_called_once_with(APP, (2, 8), 4, verify_release.CI_UNIT_SHARD_TIMEOUT_SECONDS, clean_ci=True)
        for args in (["--workers", "2"], ["--shard", "2/6", "--workers", "0"],
                     ["--shard", "2/6", "--workers", "-1"],
                     ["--shard", "2/6", "--workers", "2", "--local-units"]):
            with self.subTest(args=args), patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.run_main(*args)

    def test_worker_summary_cannot_hide_skips_or_contradict_a_passing_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "worker.log"
            worker = dict(shard="1/2", status="passed", log_path=str(log), tests_ran=100)
            sibling = Path(directory) / "sibling.log"
            sibling.write_text("passing sibling\nRan 100 tests in 1s\nOK\n", encoding="utf-8")
            other = dict(worker, shard="2/2", log_path=str(sibling))
            ids = [f"tests.test_{name}.Example.test_{i}" for name in ("a", "b") for i in range(100)]
            passed = dict(status="passed", shards=[worker, other], problems=[], failures=0, errors=0, skips=0,
                          tests_ran=len(ids), test_ids=ids, module_duration_seconds={"test_a": 1, "test_b": 1})
            for summary, reason in (("Ran 100 tests in 1s\nOK (skipped=1)", "skipped"),
                                    ("Ran 99 tests in 1s\nOK", "disagrees"),
                                    ("Ran 100 tests in 1s", "successful summary")):
                log.write_text(summary, encoding="utf-8")
                with self.subTest(summary=summary), patch("local_unit_shards.run_local_unit_tests",
                                                         return_value=passed) as run, \
                        patch.object(sys, "stdout", io.StringIO()) as out, patch.object(sys, "stderr", io.StringIO()) as err:
                    with self.assertRaises(RuntimeError):
                        verify_release.run_ci_workers(APP, (2, 6), 2, 2400)
                    self.assertIn(reason, err.getvalue())
                    self.assertIn(summary, out.getvalue())
                    self.assertNotIn("passing sibling", out.getvalue())
                    self.assertEqual(84, run.call_args.kwargs["minimum_tests"])
                    self.assertTrue(run.call_args.kwargs["serial_on_low_disk"])
                    # The shard deadline reaches the workers. A plain run asks for no clean checkout and no census.
                    self.assertEqual((2400, False, None), tuple(
                        run.call_args.kwargs[name] for name in ("timeout", "clean_ci", "census")))

    def test_validator_returns_the_count_and_keeps_its_floor_and_skip_rule(self):
        self.assertEqual(600, verify_release.validate_unittest_output("Ran 600 tests in 1.0s\n\nOK\n"))
        with self.assertRaisesRegex(ValueError, "floor"):
            verify_release.validate_unittest_output("Ran 10 tests in 1.0s\n\nOK\n")
        with self.assertRaisesRegex(ValueError, "skipped"):
            verify_release.validate_unittest_output("Ran 600 tests in 1.0s\n\nOK (skipped=2)\n")

    def test_unit_floor_scales_with_the_shard_count_and_keeps_500_unsharded(self):
        """#2667: one shard of N must meet ceil(500 / N); an unsharded run keeps 500."""
        self.assertEqual(500, verify_release.get_unit_test_floor())
        self.assertEqual(500, verify_release.get_unit_test_floor(1))
        self.assertEqual(84, verify_release.get_unit_test_floor(6))
        self.assertEqual(63, verify_release.get_unit_test_floor(8))
        self.assertEqual(72, verify_release.get_unit_test_floor(7))
        self.assertEqual(21, verify_release.get_unit_test_floor(24))
        for count in (0, -6, True, 6.0, "6", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                verify_release.get_unit_test_floor(count)

    def test_validator_refuses_a_vanished_suite_against_the_shards_own_floor(self):
        cases = (
            ((16, 24), 474, None),
            ((16, 24), 21, None),
            ((16, 24), 20, "ran only 20 tests in shard 16/24, under the 21 floor"),
            ((16, 24), 0, "ran only 0 tests in shard 16/24, under the 21 floor"),
            ((1, 6), 84, None),
            ((6, 6), 83, "ran only 83 tests in shard 6/6, under the 84 floor"),
            ((1, 1), 499, "ran only 499 tests in shard 1/1, under the 500 floor"),
            (None, 500, None),
            (None, 499, "ran only 499 tests, under the 500 floor"),
            (None, 0, "ran only 0 tests, under the 500 floor"),
        )
        for shard, ran, error in cases:
            output = f"Ran {ran} tests in 1.0s\n\nOK\n"
            for value in (output, io.StringIO(output)):
                with self.subTest(shard=shard, ran=ran, streaming=not isinstance(value, str)):
                    if error is None:
                        self.assertEqual(ran, verify_release.validate_unittest_output(value, shard=shard))
                    else:
                        with self.assertRaisesRegex(ValueError, re.escape(error)
                                                    + r".*the suite is not being found.*tests/__init__\.py"):
                            verify_release.validate_unittest_output(value, shard=shard)

    def run_unit_gate_end_to_end(self, args, ran):
        """main() through the real run_command; only the unit child is a stand-in that prints `ran`."""
        real_run_command = verify_release.run_command
        child = ("import json, sys; n = int(sys.argv[2]); "
                 "json.dump({'test_ids': [f't.{i}' for i in range(n)]}, open(sys.argv[1], 'w')); "
                 "print(f'Ran {n} tests in 1.0s'); print(); print('OK')")

        def command(label, cmd, cwd, **kwargs):
            if "--test-report" not in cmd:
                return None
            receipt = cmd[cmd.index("--test-report") + 1]
            return real_run_command(label, [sys.executable, "-c", child, receipt, str(ran)], cwd, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(verify_release, "compile_python_files", return_value=None), \
             patch.object(verify_release, "run_command", side_effect=command), \
             patch.object(verify_release, "run_api_suite", return_value={}), \
             patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO()):
            path = Path(directory) / "report.json"
            code = verify_release.main([*args, "--skip-evidence-recheck", "--json-report", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        return code, report

    def test_a_small_passing_shard_is_accepted_and_a_vanished_one_refused_end_to_end(self):
        """#2667: `ready.sh --shard 16/24` ran 474 tests, all passed, and was refused under 500."""
        for args, ran, floor in ((("--shard", "16/24"), 474, None), (("--shard", "16/24"), 21, None),
                                 (("--shard", "16/24"), 20, "shard 16/24, under the 21 floor"),
                                 (("--shard", "16/24"), 0, "shard 16/24, under the 21 floor"),
                                 (("--shard", "2/6"), 84, None),
                                 (("--shard", "2/6"), 83, "shard 2/6, under the 84 floor"),
                                 (("--shard", "1/6"), 0, "shard 1/6, under the 84 floor"),
                                 ((), 500, None), ((), 499, "tests, under the 500 floor"),
                                 ((), 0, "tests, under the 500 floor")):
            with self.subTest(args=args, ran=ran):
                code, report = self.run_unit_gate_end_to_end(args, ran)
                unit = [gate for gate in report["gates"] if gate["name"] == "unit_tests"]
                if floor is None:
                    self.assertEqual((0, "passed"), (code, report["status"]))
                    self.assertEqual(ran, unit[0]["result"]["tests_ran"])
                else:
                    self.assertEqual((1, "failed", "unit_tests"),
                                     (code, report["status"], report["failure"]["gate"]))
                    self.assertIn(f"ran only {ran} tests", report["failure"]["message"])
                    self.assertIn(floor, report["failure"]["message"])

    def run_main(self, *args, module_durations=None):
        names, commands = [], []
        if module_durations is None:
            module_durations = {"test": 1.234}

        def gate(report, name, callback):
            names.append(name)
            if name == "unit_tests":
                report["gates"].append({"name": name, "status": "passed", "result": callback()})
            return None

        def command(label, cmd, cwd, **kwargs):
            commands.append(cmd)
            if "--test-report" in cmd:
                Path(cmd[cmd.index("--test-report") + 1]).write_text(json.dumps({
                    "test_ids": [f"test.{i}" for i in range(1234)], "module_duration_seconds": module_durations}))
            return 1234

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(verify_release, "run_report_gate", side_effect=gate), \
             patch.object(verify_release, "run_report_command", side_effect=command), \
             patch.object(sys, "stdout", io.StringIO()):
            path = Path(directory) / "report.json"
            code = verify_release.main([*args, "--json-report", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        return code, names, commands, report

    def test_unsharded_and_first_shard_run_every_gate_later_shards_only_the_unit_gate(self):
        everything = ["compile_python", "test_inventory", "tracked_source_text", "evidence_index", "legacy_audit",
                      "results_index", "goal_evidence", "unit_tests", "api_contract", "api_tests"]
        for args in ((), ("--shard", "1/3")):
            with self.subTest(args=args):
                code, names, _, _ = self.run_main(*args)
                self.assertEqual((0, everything), (code, names))
        for shard in ("2/3", "3/3"):
            with self.subTest(shard=shard):
                code, names, commands, report = self.run_main("--shard", shard)
                self.assertEqual((0, ["unit_tests"]), (code, names))
                self.assertEqual(["--shard", shard], commands[0][-4:-2])
                self.assertEqual(shard, report["shard"])
                self.assertEqual(1234, report["gates"][0]["result"]["tests_ran"])
                self.assertEqual({"test": 1.234}, report["gates"][0]["result"]["module_duration_seconds"])
                self.assertEqual([f"test.{i}" for i in range(1234)], report["gates"][0]["result"]["test_ids"])

        # --check-evidence keeps all evidence checks on later shards.
        for shard in ("2/3", "3/3"):
            with self.subTest(ready_shard=shard):
                code, names, _, _ = self.run_main("--check-evidence", "--shard", shard)
                self.assertEqual((0, ["evidence_index", "legacy_audit", "results_index",
                                      "goal_evidence", "unit_tests"]), (code, names))

        # ready.sh regenerated these files already; skip the duplicate recheck.
        code, names, _, report = self.run_main("--skip-evidence-recheck")
        self.assertEqual((0, ["compile_python", "test_inventory", "tracked_source_text", "unit_tests",
                              "api_contract", "api_tests"]), (code, names))
        self.assertEqual(["skipped", "skipped", "skipped", "skipped"],
                         [gate["status"] for gate in report["gates"]
                          if gate["name"] in {"evidence_index", "legacy_audit",
                                              "results_index", "goal_evidence"}])
        code, names, _, _ = self.run_main("--skip-evidence-recheck", "--check-evidence")
        self.assertEqual((0, ["compile_python", "test_inventory", "tracked_source_text", "evidence_index",
                              "legacy_audit", "results_index", "goal_evidence",
                              "unit_tests", "api_contract", "api_tests"]), (code, names))
        code, names, _, _ = self.run_main("--skip-evidence-recheck", "--shard", "2/3")
        self.assertEqual((0, ["unit_tests"]), (code, names))

    def test_invalid_module_durations_do_not_change_a_passing_gate(self):
        malformed = (
            [1.0], {"test": True}, {"test": "1"}, {"test": -1.0},
            {"test": float("nan")}, {"test": float("1e309")},
            {"test": 10 ** 400}, {"": 1.0}, {"test": 1.0, "other": None},
        )
        for module_durations in malformed:
            with self.subTest(durations=module_durations):
                code, names, _, report = self.run_main("--shard", "2/3",
                                                       module_durations=module_durations)
                self.assertEqual((0, ["unit_tests"]), (code, names))
                result = report["gates"][0]["result"]
                self.assertEqual(1234, result["tests_ran"])
                self.assertEqual([f"test.{i}" for i in range(1234)], result["test_ids"])
                self.assertNotIn("module_duration_seconds", result.keys())

    def test_bad_shard_is_refused_before_any_gate_runs(self):
        with patch.object(verify_release, "run_report_gate") as gate, patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                verify_release.main(["--shard", "5/3"])
        self.assertEqual(2, caught.exception.code)
        gate.assert_not_called()


def passing_report(index, count, ran, **changes):
    report = {"status": "passed", "shard": f"{index}/{count}",
              "gates": [{"name": "unit_tests", "status": "passed", "result": {"tests_ran": ran, "test_ids": [f"shard{index}.test{i}" for i in range(ran)]}}]}
    report.update(changes)
    return report


class ReportTimingTests(unittest.TestCase):
    def write_run(self, root, *shards):
        for index, timings in enumerate(shards, 1):
            report = passing_report(index, len(shards), len(timings))
            result = report["gates"][0]["result"]
            result["test_ids"] = [f"tests.{name}.Case.test_one" for name in timings]
            result["module_duration_seconds"] = timings
            folder = root / str(index)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "release-report.json").write_text(json.dumps(report), encoding="utf-8")
        return str(root)

    def refresh(self, out, *args):
        with patch.object(sys, "stdout", io.StringIO()):
            self.assertEqual(0, time_unit_suite.main([*args, "--out", str(out)]))
        return sharding.get_module_durations(out)

    def test_crossed_shards_recover_costs_and_balance_real_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "weights.json"
            truth = dict(zip("abcdefgh", range(16, 0, -2), strict=True))
            # Different layouts connect each shard to both runners of the other run.
            first = self.write_run(root / "one", {"a": 24, "b": 21, "c": 18},
                                   {"d": 10, "e": 8, "f": 6, "g": 4, "h": 2})
            second = self.write_run(root / "two", {"a": 12, "c": 9, "e": 6, "g": 3},
                                    {"b": 14, "d": 10, "f": 6, "h": 2})
            single = self.refresh(out, "--from-reports", first)
            raw = {**truth, "a": 24, "b": 21, "c": 18}
            self.assertEqual(raw, single)
            self.assertEqual(json.dumps(raw, indent=1, sort_keys=True) + "\n", out.read_text(encoding="utf-8"))
            corrected = self.refresh(out, "--from-reports", first, "--from-reports", second)
            self.assertEqual(truth, corrected)

            def loads(weights):
                shards = sharding.get_test_shards(truth, weights, 2, head_start={})
                return [sum(truth[name] for name in names) for names in shards.values()]

            self.assertEqual([38, 34], loads(single))
            self.assertEqual([36, 36], loads(corrected))
            expected = json.dumps({k: float(v) for k, v in truth.items()}, indent=1, sort_keys=True) + "\n"
            self.assertEqual(expected, out.read_text(encoding="utf-8"))
            files = sorted((root / "one").rglob("release-report.json"), reverse=True)
            for args in (("--from-reports", second, first),
                         ("--from-reports", second, "--from-reports", *map(str, files))):
                self.refresh(out, *args)
                self.assertEqual(expected, out.read_text(encoding="utf-8"))

    @given(costs=st.lists(st.integers(2, 90), min_size=5, max_size=5),
           slow=st.integers(11, 20), fast=st.integers(10, 19))
    @example(costs=[16, 14, 12, 10, 8], slow=15, fast=15)
    def test_moved_modules_calibrate_even_a_module_seen_only_once(self, costs, slow, fast):
        a, b, c, d, e = costs
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one = self.write_run(root / "one", {"a": a * slow / 10, "b": b * slow / 10,
                                                "e": e * slow / 10}, {"c": c, "d": d})
            two = self.write_run(root / "two", {"a": a * fast / 20, "c": c * fast / 20}, {"b": b, "d": d})
            weights = self.refresh(root / "out", "--from-reports", one, "--from-reports", two)
            self.assertEqual(dict(zip("abcde", costs, strict=True)), weights)

    def test_median_uses_raw_seconds_and_keeps_unconnected_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            one = self.write_run(root / "one", {"zero": 0, "tiny": 0.001, "pair": 0.01, "old": 7})
            two = self.write_run(root / "two", {"zero": 0, "tiny": 0.22, "pair": 0.27})
            three = self.write_run(root / "three", {"zero": 0, "tiny": 0.46, "new": 11})
            weights = self.refresh(root / "out", "--from-reports", one, "--from-reports", two,
                                   "--from-reports", three)
            self.assertEqual({"zero": 0.1, "tiny": 0.2, "pair": 0.1, "old": 7, "new": 11}, weights)

    def test_unchanged_layout_centers_each_independent_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [self.write_run(root / str(i), {"a": a}, {"b": b}, {"tiny": 0.002})
                    for i, (a, b) in enumerate(((10, 15), (10, 20), (15, 20)))]
            self.assertEqual({"a": 10, "b": 20, "tiny": 0.1},
                             self.refresh(root / "out", "--from-reports", *runs))

    def test_earlier_runs_can_set_the_scale_without_diluting_recent_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out"
            first = self.write_run(root / "z", {"a": 8, "old": 9, "tiny": 0.01})
            second = self.write_run(root / "y", {"a": 8, "tiny": 0.04})
            last = self.write_run(root / "x", {"a": 12, "tiny": 0.45})
            args = ["--from-reports", first, second, "--from-reports", last]
            self.assertEqual({"a": 8, "old": 9, "tiny": 0.1}, self.refresh(out, *args))
            self.assertEqual({"a": 8, "old": 9, "tiny": 0.3},
                             self.refresh(out, *args, "--median-runs", "1"))
            saved = out.read_bytes()
            for invalid in (["--median-runs", "1"], [*args, "--median-runs", "0"], [*args, "--median-runs", "4"]):
                with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as caught:
                    time_unit_suite.main([*invalid, "--out", str(out)])
                self.assertEqual(2, caught.exception.code)
                self.assertEqual(saved, out.read_bytes())

    def test_one_outlier_does_not_set_the_runner_speed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stable = {f"m{i}": 10 for i in range(30)}
            runs = [self.write_run(root / str(i), {**stable, "spike": value, "probe": probe, **extra})
                    for i, (value, probe, extra) in enumerate(((2, 0.12, {}), (2, 0.28, {}),
                                                              (900, 0.31, {"new": 8})))]
            weights = self.refresh(root / "out", "--from-reports", *runs)
            self.assertEqual({**stable, "spike": 2, "probe": 0.3, "new": 8}, weights)

    def test_invalid_earlier_run_cannot_be_ignored_or_overwrite_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out"
            out.write_text("saved", encoding="utf-8")
            good = self.write_run(root / "good", {"a": 1})
            bad = root / "bad"
            bad.mkdir()

            def refuse():
                with patch.object(sys, "stderr", io.StringIO()) as error, self.assertRaises(SystemExit) as caught:
                    time_unit_suite.main(["--from-reports", str(bad), "--from-reports", good, "--out", str(out)])
                self.assertEqual(2, caught.exception.code)
                self.assertIn("error:", error.getvalue())
                self.assertEqual("saved", out.read_text(encoding="utf-8"))

            refuse()
            for value in (None, True, "1", -1, math.nan, math.inf, 10 ** 400):
                with self.subTest(value=value):
                    self.write_run(bad, {"a": value})
                    refuse()
            self.write_run(bad, {"a": 1}, {"b": 2})
            (bad / "1" / "release-report.json").unlink()
            refuse()
            (bad / "2" / "release-report.json").write_text("{", encoding="utf-8")
            refuse()

    def test_a_stall_does_not_set_the_speed_when_runners_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = [f"m{i:02d}" for i in range(24)]
            first, second, even, odd = names[:12], names[12:], names[::2], names[1::2]
            # The stalled shard also holds the only timing of "solo", so a biased speed shows in its weight.
            one = self.write_run(root / "one", dict.fromkeys(first, 15.0), {**dict.fromkeys(second, 10), "spike": 0.6})
            two = self.write_run(root / "two", {**dict.fromkeys(even, 8.0), "spike": 6, "solo": 16.0},
                                 dict.fromkeys(odd, 10))
            three = self.write_run(root / "three", dict.fromkeys(first, 12.5),
                                   {**dict.fromkeys(second, 10), "spike": 0.6})
            weights = self.refresh(root / "out", "--from-reports", one, two, three)
            self.assertEqual({**dict.fromkeys(names, 10), "spike": 0.6, "solo": 20}, weights)

    def test_timings_between_half_a_second_and_a_second_link_runners(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            links = {"l1": 0.5, "l2": 0.6, "l3": 0.7, "l4": 0.9}
            slow = self.write_run(root / "slow", {**{name: value * 1.6 for name, value in links.items()}, "big": 32})
            fast = self.write_run(root / "fast", {**links, "other": 7})
            weights = self.refresh(root / "out", "--from-reports", slow, fast)
            scale = 1.6 ** 0.5  # Two runners: each is this far from their middle speed.
            expected = {name: round(value * scale, 1) for name, value in links.items()}
            self.assertEqual({**expected, "big": round(32 / scale, 1), "other": round(7 * scale, 1)}, weights)

    def test_each_median_window_selects_its_own_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = [self.write_run(root / str(index), {"a": 8, "tiny": tiny})
                    for index, tiny in enumerate((0.02, 0.04, 0.22, 0.46))]
            for window, tiny in ((None, 0.1), (4, 0.1), (3, 0.2), (2, 0.3), (1, 0.5)):
                with self.subTest(window=window):
                    extra = [] if window is None else ["--median-runs", str(window)]
                    self.assertEqual({"a": 8, "tiny": tiny},
                                     self.refresh(root / "out", "--from-reports", *runs, *extra))

    def test_saved_times_still_refresh_without_report_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            times = root / "times.json"
            times.write_text(json.dumps({"times": {"tests.test_a.Case.test_one": 1.26,
                                                   "tests.test_a.Case.test_two": 0.01,
                                                   "tests.test_b.Case.test_one": 0}}), encoding="utf-8")
            self.assertEqual({"test_a": 1.3, "test_b": 0.1}, self.refresh(root / "out", "--from-times", str(times)))

    def test_shard_checker_imports_without_installed_packages(self):
        # tests.yml runs check_shard_reports.py before any package is installed, and it imports time_unit_suite.
        code = f"import sys; sys.path.insert(0, {str(APP)!r}); import check_shard_reports, time_unit_suite"
        result = subprocess.run([sys.executable, "-S", "-I", "-c", code], cwd=APP, capture_output=True, text=True,
                                timeout=120)
        self.assertEqual((0, ""), (result.returncode, result.stderr))


class ShardReportCheckTests(unittest.TestCase):
    def write_timed_shards(self, root, seconds, first=10):
        inventory = {}
        for index, timings in enumerate(({"test_known": 100, "test_a": first}, {"test_b": seconds}), 1):
            report = passing_report(index, 2, len(timings))
            result = report["gates"][0]["result"]
            result["test_ids"] = [f"tests.{name}.Case.test_one" for name in timings]
            result["module_duration_seconds"] = timings
            for name, identifier in zip(timings, result["test_ids"], strict=True):
                inventory[name] = [identifier]
            folder = root / str(index) / "app"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "release-report.json").write_text(json.dumps(report), encoding="utf-8")
        (root / "inventory.json").write_text(json.dumps(inventory), encoding="utf-8")

    def test_only_missing_weights_over_thirty_seconds_warn_once(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sharding, "get_module_durations", return_value={"test_known": 1}):
            root = Path(directory)
            for first, seconds, expected in ((10, 20, None), (10, 20.001, {"test_a": 10, "test_b": 20}),
                                             (0.002, 30, {"test_a": 0.1, "test_b": 30}), (10, None, None)):
                self.write_timed_shards(root, seconds, first)
                with patch.object(sys, "stdout", io.StringIO()) as output, \
                        patch.object(sys, "stderr", io.StringIO()) as errors:
                    self.assertEqual(0, checker.main([directory, "--shards", "2",
                                                      "--inventory", str(root / "inventory.json")]))
                warnings = [line for line in output.getvalue().splitlines() if line.startswith("::warning::")]
                if expected:
                    self.assertEqual(1, len(warnings))
                    pasted = json.loads(warnings[0][warnings[0].index("{"):])
                    self.assertEqual(expected, pasted)
                    self.assertEqual({"test_known": 100, **pasted}, time_unit_suite.get_report_weights(root))
                else:
                    self.assertFalse(warnings)
                if seconds is None:
                    self.assertTrue(errors.getvalue().startswith("::notice::Skipping weight comparison"))

    def test_report_seconds_reject_duplicate_modules_and_invalid_ranges(self):
        one = passing_report(1, 2, 1)
        two = passing_report(2, 2, 1)
        one["gates"][0]["result"]["module_duration_seconds"] = {"test_a": 1}
        for module, seconds in (("test_a", 2), ("test_b", -1), ("test_b", math.inf), ("test_b", math.nan)):
            with self.subTest(module=module, seconds=seconds):
                two["gates"][0]["result"]["module_duration_seconds"] = {module: seconds}
                with self.assertRaisesRegex(ValueError, "Invalid or duplicate module timing"):
                    checker.get_report_seconds([one, two])

    def test_refresh_from_reports_requires_a_complete_valid_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "weights.json"
            args = ["--from-reports", directory, "--out", str(out)]
            self.write_timed_shards(root, 0.002)
            self.assertEqual(0, time_unit_suite.main(args))
            saved = out.read_text(encoding="utf-8")
            self.assertEqual({"test_known": 100, "test_a": 10, "test_b": 0.1}, json.loads(saved))
            path = root / "2" / "app" / "release-report.json"
            original = path.read_text(encoding="utf-8")
            report = json.loads(original)
            result = report["gates"][0]["result"]
            result["test_ids"].append("tests.test_c.Case.test_one")
            result["tests_ran"] += 1
            for label, invalid in (
                ("missing timing", report),
                ("failed shard", {**json.loads(original), "status": "failed"}),
                ("gates not iterable", {**report, "gates": 5}),
                ("gate not an object", {**report, "gates": ["unit_tests"]}),
            ):
                with self.subTest(label=label), patch.object(sys, "stderr", io.StringIO()) as errors:
                    path.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaises(SystemExit) as caught:
                        time_unit_suite.main(args)
                    self.assertEqual(2, caught.exception.code)
                    self.assertIn("error:", errors.getvalue())
                    self.assertEqual(saved, out.read_text(encoding="utf-8"))
            self.write_timed_shards(root, None)
            with self.assertRaises(SystemExit):
                time_unit_suite.main(args)
            (root / "2" / "app" / "release-report.json").unlink()
            with self.assertRaises(SystemExit):
                time_unit_suite.main(args)
            self.assertEqual(saved, out.read_text(encoding="utf-8"))

    def test_fixture_reuse_does_not_discover_imported_test_classes_twice(self):
        from tests import (test_saved_book_publication, test_speaker_repair_publication,
                           test_stage4_checkpoint_runner, test_stage4_parallel_wavs)
        modules = (test_saved_book_publication, test_speaker_repair_publication,
                   test_stage4_checkpoint_runner, test_stage4_parallel_wavs)
        identifiers = [test.id() for module in modules for test in sharding.get_leaf_tests(
            unittest.defaultTestLoader.loadTestsFromModule(module))]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        for module in modules:
            self.assertTrue(any(identifier.startswith(module.__name__ + ".")
                                for identifier in identifiers))

    def test_cli_refuses_equal_count_duplicate_omitted_unknown_and_missing_id_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps({"test_synthetic": ["one", "two"]}))
            for label, second in (("valid", ["two"]), ("duplicate", ["one"]),
                                  ("unknown", ["unknown"]), ("missing receipt", None)):
                with self.subTest(case=label):
                    for index, ids in ((1, ["one"]), (2, second)):
                        folder = root / f"shard-{index}"
                        folder.mkdir(exist_ok=True)
                        report = passing_report(index, 2, 1)
                        result = report["gates"][0]["result"]
                        if ids is None:
                            result.pop("test_ids")
                        else:
                            result["test_ids"] = ids
                        (folder / "release-report.json").write_text(json.dumps(report))
                    with patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO()):
                        code = checker.main([str(root), "--shards", "2", "--inventory", str(inventory)])
                    self.assertEqual(0 if label == "valid" else 1, code)

    good = [passing_report(1, 3, 2000), passing_report(2, 3, 2000), passing_report(3, 3, 2326)]

    def errors(self, reports, expected=6326, count=3):
        return checker.get_shard_report_errors(reports, count, expected)

    def test_a_complete_set_is_accepted(self):
        self.assertEqual([], self.errors(self.good))

    def test_every_way_of_losing_or_doubling_a_test_is_refused(self):
        cases = {
            "missing shard": self.good[:2],
            "duplicate shard number": [self.good[0], self.good[0], self.good[2]],
            "one module dropped (short count)": [self.good[0], self.good[1], passing_report(3, 3, 2325)],
            "one module run twice (long count)": [self.good[0], self.good[1], passing_report(3, 3, 2327)],
            "failed shard": [self.good[0], passing_report(2, 3, 2000, status="failed"), self.good[2]],
            "no tests_ran recorded": [self.good[0], self.good[1],
                                      {"status": "passed", "shard": "3/3", "gates": [{"name": "unit_tests", "status": "passed"}]}],
            "no unit gate": [self.good[0], self.good[1], {"status": "passed", "shard": "3/3", "gates": []}],
            "unsharded report mixed in": [self.good[0], self.good[1], {"status": "passed", "gates": []}],
            "run as a different shard count": [self.good[0], self.good[1], passing_report(3, 4, 2326)],
        }
        for name, reports in cases.items():
            with self.subTest(name):
                self.assertTrue(self.errors(reports), name)

    def test_command_line_reads_reports_at_any_depth_and_sets_the_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps({"test_a": [f"shard1.test{i}" for i in range(2)], "test_b": [f"shard2.test{i}" for i in range(4)]}), encoding="utf-8")
            for index, ran in ((1, 2), (2, 4)):
                folder = root / f"artifact-{index}" / "app"
                folder.mkdir(parents=True)
                (folder / "release-report.json").write_text(json.dumps(passing_report(index, 2, ran)), encoding="utf-8")
            (root / "artifact-1" / "app" / "base-release-report.json").write_text("{}", encoding="utf-8")  # ignored
            with patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(0, checker.main([str(root), "--shards", "2", "--inventory", str(inventory)]))
            inventory.write_text(json.dumps({"test_a": [f"shard1.test{i}" for i in range(2)], "test_b": [f"shard2.test{i}" for i in range(5)]}), encoding="utf-8")
            with patch.object(sys, "stderr", io.StringIO()):
                self.assertEqual(1, checker.main([str(root), "--shards", "2", "--inventory", str(inventory)]))

    def test_real_inventory_total_matches_its_modules(self):
        self.assertEqual(sum(len(v) for v in INVENTORY.values()), checker.get_inventory_total())


class CiArtifactSelectionTests(unittest.TestCase):
    sha = "a" * 40
    run_id = "38079958337"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "artifacts"
        self.root.mkdir()
        self.inventory = Path(directory.name) / "inventory.json"
        self.inventory.write_text(json.dumps({"fixture": [f"shard{i}.test0" for i in (1, 2, 3)]}))

    def artifact(self, index, attempt, status="passed", *, sha=None, run_id=None, report=True):
        folder = self.root / (f"release-verification-report-run-{run_id or self.run_id}"
                              f"-sha-{sha or self.sha}-attempt-{attempt}-shard-{index - 1}")
        folder.mkdir()
        if report:
            (folder / "release-report.json").write_text(json.dumps(passing_report(index, 3, 1, status=status)))
        return folder

    def check(self, attempt=2):
        with patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO()):
            return checker.main([str(self.root), "--shards", "3", "--inventory", str(self.inventory),
                                 "--run-id", self.run_id, "--run-attempt", str(attempt), "--commit-sha", self.sha])

    def test_stale_failed_duplicate_is_replaced_on_partial_retry(self):
        for index in (1, 2, 3):
            self.artifact(index, 1, "failed" if index == 3 else "passed")
        self.artifact(3, 2)
        reports = [json.loads(p.read_text()) for p in self.root.rglob("release-report.json")]
        self.assertTrue(checker.get_shard_report_errors(reports, 3, 3))
        self.assertEqual(0, self.check())
        selected = checker.load_ci_reports(self.root, 3, self.run_id, 2, self.sha)
        self.assertEqual(["passed"] * 3, [report["status"] for report in selected])

    def test_full_retry_and_aggregate_only_retry_select_by_attempt_not_mtime(self):
        import os
        for index in (1, 2, 3):
            self.artifact(index, 1, "failed")
            folder = self.artifact(index, 2)
            os.utime(folder, (1, 1))
        self.assertEqual(0, self.check())
        self.assertEqual(0, self.check(attempt=3))

    def test_latest_failure_never_falls_back_to_an_older_pass(self):
        for index in (1, 2, 3):
            self.artifact(index, 1)
        self.artifact(3, 2, "failed")
        self.assertEqual(1, self.check())

    def test_missing_shard_and_missing_latest_report_fail_closed(self):
        self.artifact(1, 1)
        self.artifact(2, 1)
        self.assertEqual(1, self.check())
        self.artifact(3, 1)
        self.artifact(3, 2, report=False)
        self.assertEqual(1, self.check())

    def test_incompatible_run_head_future_attempt_and_report_shard_are_rejected(self):
        for case in ("run", "head", "future", "shard", "legacy", "duplicate report", "malformed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                original = self.root
                self.root = Path(directory)
                for index in (1, 2, 3):
                    self.artifact(index, 1)
                folder = self.artifact(3, 3 if case == "future" else 2,
                                       run_id="99" if case == "run" else None,
                                       sha="b" * 40 if case == "head" else None)
                if case == "shard":
                    (folder / "release-report.json").write_text(json.dumps(passing_report(2, 3, 1)))
                elif case == "legacy":
                    folder.rename(self.root / "release-verification-report-shard-2")
                elif case == "duplicate report":
                    (folder / "nested").mkdir()
                    (folder / "nested" / "release-report.json").write_text("{}")
                elif case == "malformed":
                    (folder / "release-report.json").write_text("{")
                self.assertEqual(1, self.check())
                self.root = original

    def test_selected_reports_still_enforce_exact_test_identities(self):
        for index in (1, 2, 3):
            folder = self.artifact(index, 2)
        report = passing_report(3, 3, 1)
        report["gates"][0]["result"]["test_ids"] = ["shard2.test0"]
        (folder / "release-report.json").write_text(json.dumps(report))
        self.assertEqual(1, self.check())


if __name__ == "__main__":
    unittest.main()
