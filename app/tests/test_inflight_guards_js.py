"""Exercise overlapping clicks in the actual page scripts with deferred API replies."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class InflightGuardTests(unittest.TestCase):
    def run_scenario(self, scenario):
        script = Path(__file__).with_name('inflight_guards.cjs')
        result = subprocess.run(
            ['node', str(script), scenario], env={**os.environ, 'PYTHON': sys.executable},
            capture_output=True, encoding='utf-8', timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_double_click_during_post_and_retry_after_success_or_failure(self):
        self.run_scenario('doubleClicks')

    def test_distinct_items_run_together_but_apply_all_excludes_single(self):
        self.run_scenario('distinctItems')

    def test_cancellation_and_empty_line_release_before_retry(self):
        self.run_scenario('cancellations')

    def test_single_reviews_share_guard_through_confirmations_and_post(self):
        self.run_scenario('singleReviews')

    def test_missing_action_container_does_not_block_generation(self):
        self.run_scenario('missingActions')
