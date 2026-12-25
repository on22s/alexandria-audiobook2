"""The time-skip check's scorer: chapters from headings, flicker, one-band tolerance."""
import unittest

from experiments import time_skip_traits as ts


def _say(speaker, age, text="x"):
    return {
        "speaker": speaker,
        "text": text,
        "speaker_gender": "male",
        "speaker_age_group": age,
        "speaker_ageless": False,
    }


def _head(n):
    return {"speaker": "NARRATOR", "text": f"Chapter {n}: Title"}


class TimeSkipScorerTest(unittest.TestCase):
    def test_chapters_come_from_heading_entries(self):
        self.assertEqual(
            [0, 3, 3, 8],
            ts.get_chapters([_say("A", "adult"), _head(3), _say("A", "toddler"), _head(8)]),
        )

    def test_a_heading_inside_narration_counts_and_the_contents_page_does_not(self):
        toc = {
            "speaker": "NARRATOR",
            "text": "Prologue\n\nChapter 1: A\n\nChapter 2: B\n\nChapter 3: C",
        }
        inline = {
            "speaker": "NARRATOR",
            "text": "Wait.\n\nChapter 6:\nReasons for Respect\n\nI had not",
        }
        self.assertEqual(
            [0, 0, 6, 6],
            ts.get_chapters([toc, _say("A", "adult"), inline, _say("A", "child")]),
        )

    def test_flicker_counts_two_band_reversals_only(self):
        self.assertEqual(1, ts.get_flips(["child", "adult", "child"]))
        self.assertEqual(0, ts.get_flips(["teen", "young_adult", "teen"]))
        self.assertEqual(0, ts.get_flips(["infant", "toddler", "child"]))

    def test_a_correct_timeline_passes_and_an_adult_mind_fails(self):
        good = (
            [_head(1)]
            + [_say("ROWAN", "infant")] * 10
            + [_head(3)]
            + [_say("ROWAN", "toddler")] * 10
            + [_head(5)]
            + [_say("ROWAN", "young_child")] * 10
            + [_head(8)]
            + [_say("ROWAN", "child")] * 10
        )
        result = ts.score_run(good, protagonist=("ROWAN",))
        self.assertTrue(all(result["checks"].values()), result["checks"])
        adult_mind = [
            _head(n) if i % 2 == 0 else _say("ROWAN", "adult")
            for n in (1, 3, 5, 8)
            for i in (0, 1)
        ]
        bad = ts.score_run(adult_mind, protagonist=("ROWAN",))
        self.assertFalse(bad["checks"]["1_timeline"])
        self.assertEqual(4, bad["adult_lines_after_prologue"])


if __name__ == "__main__":
    unittest.main()
