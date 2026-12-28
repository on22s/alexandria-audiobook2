"""Property test for the saved results of the separate persona parts (#4307).

After any order of part 1, part 2 and edits, over any characters and states: each target has exactly what was saved
for it last, and a new persona drops the description that was written from the older one.

Synthetic names only. Deterministic and bounded via `tests/hypothesis_profile.py`.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from elinalise_persona_parts import (
    PersonaSteps,
    get_targets_without_input,
    get_unfinished_targets,
)
from elinalise_advanced_personas import _character_ref_path
from tests import hypothesis_profile

NAMES = ("BETH", "Beth", "JOSÉ", "Dr. O'Neil, Jr.", "..", "a/b")
STATES = tuple({"version_id": "state_" + digit * 24, "speaker": "BETH", "segment_sha256": digit * 64} for digit in "12")
TARGETS = [(name, None) for name in NAMES] + [("BETH", state) for state in STATES]
STEPS = st.lists(st.tuples(st.sampled_from(["persona", "description", "edit"]), st.sampled_from(TARGETS), st.text(max_size=8)),
                 max_size=8)


class PersonaStepsPropertyTests(unittest.TestCase):
    @example([
        ("persona", ("BETH", None), ""),
        ("description", ("BETH", None), "Warm."),
        ("edit", ("BETH", None), "Bright."),
        ("persona", ("BETH", None), ""),
    ])
    @example([
        ("persona", ("BETH", STATES[0]), ""),
        ("description", ("BETH", STATES[0]), "Young."),
        ("edit", ("BETH", STATES[0]), "Older."),
        ("persona", ("BETH", STATES[0]), ""),
    ])
    @example([
        ("persona", ("BETH", None), ""),
        ("persona", ("Beth", None), ""),
        ("persona", ("..", None), ""),
        ("persona", ("a/b", None), ""),
        ("description", ("..", None), "Dots."),
        ("edit", ("..", None), "Edited dots."),
    ])
    @given(STEPS)
    def test_every_target_keeps_exactly_its_last_results(self, actions):
        # Every save waits for the disk. This test reads the file back at once, so it needs no such wait.
        with tempfile.TemporaryDirectory() as root, patch("utils.os.fsync"):
            steps, expected = PersonaSteps(root, "book", "sha"), {}
            for number, (action, (speaker, state), text) in enumerate(actions):
                key = (speaker, state["version_id"] if state else None)
                if action == "persona":
                    ref_dir = Path(steps.dir) / f"generation_{number}"
                    ref_dir.mkdir(parents=True)
                    Path(_character_ref_path(ref_dir, speaker)).write_text(json.dumps({"name": speaker}), encoding="utf-8")
                    steps.save_personas([speaker], state, ref_dir)
                    expected[key] = {"dir": str(ref_dir), "description": "", "ref_text": ""}
                elif key in expected:
                    ref_text = text[::-1] if action == "description" else None
                    steps.save_description(speaker, state, text, ref_text)
                    expected[key]["description"] = text
                    if ref_text is not None:
                        expected[key]["ref_text"] = ref_text
            found = {}
            for (speaker, state), record in zip(TARGETS, steps.get_records(TARGETS), strict=True):
                if record is not None:
                    found[speaker, state["version_id"] if state else None] = {
                        "dir": steps.get_ref_dir(record), "description": record["description"], "ref_text": record["ref_text"]}
            self.assertEqual({key: {**value, "dir": os.path.normpath(value["dir"])} for key, value in expected.items()},
                             {key: {**value, "dir": os.path.normpath(value["dir"])} for key, value in found.items()})

            def get_keys(targets):
                return {(speaker, state["version_id"] if state else None) for speaker, state in targets}
            every = get_keys(TARGETS)
            described = {key for key, value in expected.items() if value["description"]}
            self.assertEqual(every - expected.keys(), get_keys(get_unfinished_targets(steps, "personas", TARGETS)))
            self.assertEqual(every - described, get_keys(get_unfinished_targets(steps, "descriptions", TARGETS)))
            self.assertEqual(every, get_keys(get_unfinished_targets(steps, "voices", TARGETS)))
            self.assertEqual(set(), get_keys(get_targets_without_input(steps, "personas", TARGETS)))
            self.assertEqual(every - expected.keys(), get_keys(get_targets_without_input(steps, "descriptions", TARGETS)))
            self.assertEqual(every - described, get_keys(get_targets_without_input(steps, "voices", TARGETS)))

    def test_the_shared_profile_is_in_force(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS], list(configured.values()))


if __name__ == "__main__":
    unittest.main()
